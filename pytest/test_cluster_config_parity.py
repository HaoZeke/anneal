# Copyright (c) anneal developers
"""Parity tests for anneal.Config and cluster_search scaled/custom configs."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import re

import numpy as np
import pytest

import anneal

# Record of the native search on LJ4 with n=4, budget=120, seed=29,
# length_scale=2, energy_scale=3 and the quench of rgmin 1.6.2. The Rust test
# `scaled_four_point_lj_search_seed_29_preserves_dimension` in
# `src/methods/cluster_hopping.rs` runs the same search and holds the same
# record, so a quench that takes other steps moves both.
SEED_29_ENERGY = -5.999999973829119
SEED_29_HOPS = 2


def test_with_scales_defaults_match_rust_config_exactly():
    cfg = anneal.Config.with_scales(13, 1.0, 1.0)
    assert cfg.n_points == 13
    assert cfg.rigid_body is False
    assert cfg.move_library == "atomic"
    assert cfg.burst_moves is False
    assert cfg.length_scale == 1.0
    assert cfg.energy_scale == 1.0
    assert cfg.temperature == 0.8
    assert cfg.bias_height == 0.25
    assert cfg.bias_gamma == 5.0
    assert cfg.basin_stride == 1
    assert cfg.merge_radius == 0.7
    assert cfg.keying == "distances"
    assert cfg.keying_sigma == 2.5
    assert cfg.morphology_scale == 1.0
    assert cfg.shape_keyed is False
    assert cfg.theta == 0.5
    assert cfg.budget_window is False
    assert cfg.allocate_moves is False
    assert cfg.adaptive_height is False
    assert cfg.max_hops is None
    assert cfg.replicas == 1
    assert cfg.swap_period == 50
    assert cfg.bias_by_rung is False
    assert cfg.contextual_moves is False
    assert cfg.contextual_floor == 0.1
    assert cfg.bayes_screen is False
    assert cfg.bayes_exploration == 0.1
    assert cfg.bayes_threshold == 0.05
    assert cfg.bayes_warmup == 300
    assert cfg.flat_histogram is False
    assert cfg.flat_sweep == 400
    assert cfg.flat_quantile == 0.5
    assert cfg.statistical_temperature is False
    assert cfg.energy_bias is False
    assert cfg.depth_reward is False
    assert cfg.arm_selection == "posterior"
    assert cfg.novel_reward is False
    assert cfg.soft_perturb is False
    assert cfg.soft_modes == 6
    assert cfg.soft_steps == 30
    assert cfg.cov_perturb is False
    assert cfg.staged_quench is False
    assert cfg.settle_iters == 20
    assert cfg.species is None
    assert cfg.species_sigma is None
    assert cfg.bond_tolerance == 1.25
    assert cfg.frozen is None
    assert cfg.active_region is None
    assert cfg.track_funnels is False
    assert cfg.funnel_period == 20_000
    assert cfg.symmetrise_on_stall is False
    assert cfg.point_symmetrise is False
    assert cfg.point_symmetrise_on_new is False
    assert cfg.orbit_complete_on_new is False
    assert cfg.orbit_arm is False
    assert cfg.orbit_core == "fraction"
    assert cfg.surface_hop_on_best is False
    assert cfg.soap_repel is False
    assert cfg.exchange_metropolis is False
    assert cfg.md_escape is False
    assert cfg.md_escape_dt == 0.005
    assert cfg.md_escape_kinetic == 1.0
    assert cfg.md_escape_minima == 2
    assert cfg.md_escape_max_steps == 2_000
    assert cfg.md_escape_soften == 0
    assert cfg.shared_deposits == 8
    assert cfg.shared_visit_policy == "tabu"
    assert cfg.jump_on_stall is False
    assert cfg.jump_patience == 5_000
    assert cfg.jump_steps == 10
    assert cfg.symmetrise_core_fraction == 0.6
    assert cfg.point_symmetrise_every_accept is False
    assert cfg.continuous_symmetry == {"group": "off"}
    assert cfg.detected_symmetry is False
    assert cfg.symmetrise_patience == 2_000
    assert cfg.tabu_on_stall is False
    assert cfg.tabu_capacity == 8
    assert cfg.stall_count == "empty_funnel"
    assert cfg.gradient_free_climb == "fallthrough"
    assert cfg.plateau_climb == "directed"
    assert cfg.angular_moves is False
    assert cfg.angular_target == 0.5
    assert cfg.restart_on_stall is False
    assert cfg.restart_patience == 5_000
    assert cfg.calibrate_radius is False
    assert cfg.calibrate_quantile == 0.9
    assert cfg.calibrate_warmup == 200
    assert cfg.minima_hopping is False
    assert cfg.escape_lanczos_steps == 16
    assert cfg.escape_overshoot == 1.5
    assert cfg.escape_max_climb == 24
    assert cfg.escape_on_stall is False
    assert cfg.retry_noop_stall_leave is False
    assert cfg.align_directed_stall_source is False
    assert cfg.trail_on_stall is False
    assert cfg.escape_stall_patience == 5_000
    assert cfg.escape_stall_factor == 2.0
    assert cfg.ladder_top == 4.0
    assert cfg.ladder_mode == "shipped"
    assert cfg.ladder_window == 10
    assert cfg.ladder_pilot == 200
    assert cfg.return_screen is False
    assert cfg.soap_class_residual is False
    assert cfg.soap_mode == "flexible"
    assert cfg.return_polish == 0
    assert cfg.return_polish_after == 0
    assert cfg.path_on_stall is False
    assert cfg.stall_patience == 60
    assert cfg.path_images == 9
    assert cfg.anneal_diversity is False
    assert cfg.prior_soap is True
    assert cfg.general_collective is False
    assert cfg.cap_twist is False
    assert cfg.homotop_descent is True
    assert cfg.homotop_ranked is True
    assert cfg.homotop_window is True
    assert cfg.homotop_reorder is False
    assert cfg.diversity_floor == 0.75
    assert cfg.height_revisits == 4.0
    assert cfg.calibrated_screen is True
    assert cfg.finish_improving is True
    assert cfg.screen_steps == 25
    assert cfg.adaptive_screen is False
    assert cfg.precondition_bonds is False
    assert cfg.capped_lindh_quench is False
    assert cfg.local_step == "lbfgs"
    assert cfg.answer_gradient == 0.0
    assert cfg.trace_quenched is False
    assert cfg.long_ranged is False
    assert cfg.plateau_heat is False
    assert cfg.polish_records == 0
    assert cfg.surrogate_tolerance == 0.5
    assert cfg.delayed_acceptance is False
    assert cfg.construct_width == 4
    assert cfg.probe_screen is False
    assert cfg.quench_warmup == 4
    assert cfg.quench_confidence == 2.0
    assert cfg.quench_once is False
    assert cfg.target_energy is None
    assert cfg.improvement_rewards is False
    assert cfg.incumbent_gap == 0.0
    assert cfg.relax_steps == 200
    assert cfg.reoccupy_interval == 5_000
    assert cfg.energy_lattice is False
    assert cfg.pair_range is None
    assert cfg.call_floor is None
    assert cfg.call_floor_elements is None
    assert cfg.displacement_only is False
    assert cfg.superbasin_report is False
    assert cfg.superbasin_escape is False
    assert cfg.superbasin_period == 2_000
    assert cfg.energy_trace is False
    assert cfg.superbasin_quotient is False
    assert cfg.superbasin_features is False
    assert cfg.witness_tripleton_ceiling is False
    assert cfg.ring_moves is False
    assert cfg.hold_stereocentres is False
    assert cfg.measured_energy_scale is False
    assert cfg.branch_on_stall is False
    assert cfg.adaptive_search is False
    assert cfg.stream_hold is False


def test_config_constructors_and_digests_match_rust_presets():
    rec = anneal.Config.recommended(13)
    adaptive = anneal.Config.recommended_adaptive(13)
    assert adaptive.adaptive_search is True
    assert adaptive.stream_hold is True
    assert adaptive.replicas == 2
    rec_scaled = anneal.Config.recommended_with_scales(13, 1.0, 1.0)
    rec_lj = anneal.Config.recommended_for_pair(13, "lj")
    assert rec.resolved_sha256() == rec_scaled.resolved_sha256()
    assert rec.resolved_sha256() == rec_lj.resolved_sha256()
    assert rec.relax_steps == 1000
    assert rec.energy_lattice is True
    assert rec.continuous_symmetry == {"group": "measure", "interval": 10}

    morse_cfg = anneal.Config.recommended_for_pair(13, "morse", rho=6.0)
    morse_pot = anneal.PairPotential.morse(13, 6.0)
    assert math.isclose(morse_cfg.length_scale, morse_pot.length_scale, rel_tol=1e-12)

    fc = anneal.Config.for_cluster(13)
    fc_scaled = anneal.Config.for_cluster_with_scales(13, 1.0, 1.0)
    assert fc.resolved_sha256() == fc_scaled.resolved_sha256()
    assert fc.orbit_core == "both"

    dual = anneal.Config.for_cluster_dual_core(13)
    dual_method = fc.with_dual_orbit_core()
    assert dual.resolved_sha256() == dual_method.resolved_sha256()
    assert dual.orbit_complete_on_new is True
    assert dual.restart_on_stall is True
    assert dual.restart_patience == 4_000

    pack = anneal.Config.packing_superbasin(38)
    assert pack.adaptive_height is True
    assert pack.height_revisits == 20.0

    tip = anneal.Config.for_tip4p(6)
    assert tip.rigid_body is True
    assert tip.move_library == "rigid_body"
    assert tip.temperature == 2.0
    assert tip.relax_steps == 80
    assert tip.screen_steps == 15

    mol = anneal.Config.for_molecular([8, 1, 1], [[0, 1, 2]], 1.0)
    rmol = anneal.Config.recommended_molecular([8, 1, 1], [[0, 1, 2]], 1.0)
    assert mol.move_library == "molecular"
    assert mol.local_step == "lbfgs"
    assert rmol.local_step == "auto"
    assert rmol.ring_moves is True
    assert rmol.hold_stereocentres is True
    assert rmol.measured_energy_scale is True

    parsed = json.loads(rec.resolved_json())
    assert parsed["schema"] == "anneal-cluster-config-v1"
    assert parsed["n_points"] == 13
    assert len(rec.resolved_sha256()) == 64


def test_config_builders_mutations_and_prior_validators():
    cfg = anneal.Config.recommended(6)
    assert cfg.monoatomic() is True
    assert cfg.packing_cna_applies() is True
    assert cfg.start_radius() == cfg.container

    bimet = cfg.with_species([29, 29, 29, 79, 79, 79], [1.0, 1.0, 1.0, 1.2, 1.2, 1.2])
    assert bimet.monoatomic() is False
    assert bimet.packing_cna_applies() is False
    assert bimet.species == [29, 29, 29, 79, 79, 79]

    mol_split = anneal.Config.recommended_molecular([6, 6, 6], [[0], [1, 2]], 1.0)
    coords = np.array([0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 2.2, 1.2, 0.0], dtype=np.float64)
    merged = mol_split.with_flexible_molecules(coords)
    assert merged is not None
    assert merged.with_flexible_molecules(coords) is None

    cloned = cfg.copy()
    cloned.temperature = 1.25
    cloned.relax_steps = 400
    cloned.keying = "q4q6"
    cloned.ladder_mode = "reversible"
    cloned.soap_mode = "off"
    cloned.arm_selection = "uniform"
    cloned.shared_visit_policy = "recognition"
    cloned.orbit_core = "shells"
    cloned.continuous_symmetry = ("inversion", 5)
    cloned.pair_range = (3.0, 1.0)
    cloned.max_hops = 25
    cloned.target_energy = -12.5
    assert cfg.temperature == 0.8
    assert cloned.temperature == 1.25
    assert cloned.relax_steps == 400
    assert cloned.keying == "q4q6"
    assert cloned.ladder_mode == "reversible"
    assert cloned.soap_mode == "off"
    assert cloned.arm_selection == "uniform"
    assert cloned.shared_visit_policy == "recognition"
    assert cloned.orbit_core == "shells"
    assert cloned.continuous_symmetry == {"group": "inversion", "interval": 5}
    assert cloned.pair_range == (3.0, 1.0)
    assert cloned.max_hops == 25
    assert cloned.target_energy == -12.5

    with pytest.raises(ValueError, match="was removed"):
        cloned.continuous_symmetry = {
            "group": "measure",
            "interval": 10,
            "reseed_hops": 4,
        }

    assert anneal.Config.parse_prior_switches("") == {"soap": True, "all_off": False}
    assert anneal.Config.parse_prior_switches("0") == {"soap": False, "all_off": True}
    assert anneal.Config.parse_prior_switches("soap") == {"soap": False, "all_off": False}
    with pytest.raises(ValueError, match="was removed"):
        anneal.Config.parse_prior_switches("reseed")
    anneal.Config.check_removed_env()


def test_cluster_search_scaled_presets_and_custom_config_match_rust():
    lj4 = anneal.PairPotential.lennard_jones(4)

    rec_plain = anneal.cluster_search(lj4, None, 4, 300, seed=9, recommended=True)
    rec_unit_scale = anneal.cluster_search(
        lj4,
        None,
        4,
        300,
        seed=9,
        recommended=True,
        length_scale=1.0,
        energy_scale=1.0,
    )
    rec_cfg = anneal.cluster_search(
        lj4,
        None,
        4,
        300,
        seed=9,
        config=anneal.Config.recommended(4),
    )
    assert math.isclose(rec_plain["best_energy"], rec_unit_scale["best_energy"], rel_tol=1e-12)
    assert rec_plain["hops"] == rec_unit_scale["hops"]
    assert math.isclose(rec_plain["best_energy"], rec_cfg["best_energy"], rel_tol=1e-12)
    assert rec_plain["hops"] == rec_cfg["hops"]

    fc_plain = anneal.cluster_search(lj4, None, 4, 300, seed=9, recommended=False)
    fc_unit_scale = anneal.cluster_search(
        lj4,
        None,
        4,
        300,
        seed=9,
        recommended=False,
        length_scale=1.0,
        energy_scale=1.0,
    )
    fc_cfg = anneal.cluster_search(
        lj4,
        None,
        4,
        300,
        seed=9,
        config=anneal.Config.for_cluster(4),
    )
    assert math.isclose(fc_plain["best_energy"], fc_unit_scale["best_energy"], rel_tol=1e-12)
    assert fc_plain["hops"] == fc_unit_scale["hops"]
    assert math.isclose(fc_plain["best_energy"], fc_cfg["best_energy"], rel_tol=1e-12)
    assert fc_plain["hops"] == fc_cfg["hops"]

    capped_cfg = anneal.Config.recommended(4)
    capped_cfg.max_hops = 2
    capped_out = anneal.cluster_search(lj4, None, 4, 2000, seed=9, config=capped_cfg)
    assert capped_out["hops"] <= 2

    with pytest.raises(ValueError, match="must match n"):
        anneal.cluster_search(lj4, None, 5, 200, config=capped_cfg)
    with pytest.raises(ValueError, match="excludes"):
        anneal.cluster_search(lj4, None, 4, 200, config=capped_cfg, length_scale=1.2)
    with pytest.raises(ValueError, match="config excludes"):
        anneal.cluster_search(lj4, None, 4, 200, config=capped_cfg, bonds=[[0, 1], [0, 2]])
    with pytest.raises(ValueError, match="excludes"):
        anneal.cluster_search(
            lj4,
            None,
            4,
            200,
            species=[8, 1, 1, 8],
            groups=[[0, 1, 2], [3]],
            start=np.zeros(12, dtype=np.float64),
            bonds=[[0, 1], [0, 2]],
        )


def test_scaled_native_four_point_lj_seed_29_regression():
    lj4 = anneal.PairPotential.lennard_jones(4)
    out = anneal.cluster_search(
        lj4,
        None,
        4,
        120,
        seed=29,
        length_scale=2.0,
        energy_scale=3.0,
    )
    assert out["best"].shape == (12,)
    assert np.all(np.isfinite(out["best"]))
    # Filled from a run of this seed, budget, and scale.
    assert out["best_energy"] == pytest.approx(SEED_29_ENERGY, abs=1e-9)
    assert out["hops"] == SEED_29_HOPS

    for seed in (0, 7, 13, 29, 41):
        res = anneal.cluster_search(
            lj4,
            None,
            4,
            120,
            seed=seed,
            length_scale=2.5,
            energy_scale=3.0,
        )
        assert res["best"].shape == (12,)
        assert math.isfinite(res["best_energy"])


def test_scaled_communicating_and_derived_presets_match_explicit_config():
    """Scaled communicating and derived presets follow the same fields a
    caller would set by hand, and the search agrees with that config."""
    lj4 = anneal.PairPotential.lennard_jones(4)
    scale, escale = 2.0, 3.0
    n, budget, seed = 4, 80, 2

    unit = anneal.cluster_search(lj4, None, n, budget, seed=seed, communicating=True)
    scaled = anneal.cluster_search(
        lj4,
        None,
        n,
        budget,
        seed=seed,
        communicating=True,
        length_scale=scale,
        energy_scale=escale,
    )
    explicit = anneal.Config.for_cluster_with_scales(n, scale, escale)
    explicit.allocate_moves = True
    explicit.return_screen = True
    explicit.orbit_complete_on_new = True
    explicit.orbit_core = "fraction"
    explicit.shared_deposits = 0
    explicit.shared_visit_policy = "recognition"
    explicit.surfaces = [("relative", 0.7, escale / scale**4)]
    explicit.continuous_symmetry = ("measure", 10)
    assert explicit.temperature == pytest.approx(0.8 * escale)
    assert explicit.merge_radius == pytest.approx(0.7 * scale)
    assert explicit.surfaces[0]["beta"] == pytest.approx(escale / scale**4)
    by_hand = anneal.cluster_search(lj4, None, n, budget, seed=seed, config=explicit)
    assert scaled["merge_radius"] == pytest.approx(scale * unit["merge_radius"])
    assert scaled["escape_threshold"] == pytest.approx(escale * unit["escape_threshold"])
    assert scaled["best_energy"] == pytest.approx(by_hand["best_energy"], rel=0, abs=1e-12)
    assert scaled["hops"] == by_hand["hops"]

    unit_d = anneal.cluster_search(lj4, None, n, budget, seed=seed, derived=True)
    scaled_d = anneal.cluster_search(
        lj4,
        None,
        n,
        budget,
        seed=seed,
        derived=True,
        length_scale=scale,
        energy_scale=escale,
    )
    derived = anneal.Config.recommended_with_scales(n, scale, escale)
    derived.budget_window = True
    derived.bayes_screen = True
    screen, relax = derived.screen_steps, derived.relax_steps
    derived.bayes_threshold = (relax - screen) / (2 * relax - screen)
    assert derived.budget_window is True
    assert derived.bayes_screen is True
    assert derived.relax_steps == 1000
    assert derived.temperature == pytest.approx(0.8 * escale)
    by_hand_d = anneal.cluster_search(lj4, None, n, budget, seed=seed, config=derived)
    assert scaled_d["merge_radius"] == pytest.approx(scale * unit_d["merge_radius"])
    assert scaled_d["escape_threshold"] == pytest.approx(escale * unit_d["escape_threshold"])
    assert scaled_d["best_energy"] == pytest.approx(by_hand_d["best_energy"], rel=0, abs=1e-12)
    assert scaled_d["hops"] == by_hand_d["hops"]


def _sorted_pair_distances(flat: np.ndarray) -> np.ndarray:
    pts = np.asarray(flat, dtype=np.float64).reshape(-1, 3)
    dists = [
        float(np.linalg.norm(pts[i] - pts[j]))
        for i in range(len(pts))
        for j in range(i + 1, len(pts))
    ]
    return np.asarray(sorted(dists), dtype=np.float64)


def test_scaled_stock_species_and_rigid_cluster_search_covariance():
    blj = anneal.BinaryLennardJones(3, 3, sigma_ab=1.05, sigma_bb=1.4)
    species = [1, 1, 1, 2, 2, 2]
    sigmas = [1.0, 1.0, 1.0, 1.4, 1.4, 1.4]
    scale = 8.0
    escale = 3.0

    def obj_scaled(x: np.ndarray) -> float:
        return escale * float(blj.eval(x / scale))

    def grad_scaled(x: np.ndarray) -> np.ndarray:
        return (escale / scale) * np.asarray(blj.grad(x / scale), dtype=np.float64)

    stock_unit = anneal.cluster_search(
        blj,
        None,
        6,
        1500,
        seed=3,
        species=species,
        sigmas=sigmas,
    )
    stock_unscaled_on_scaled = anneal.cluster_search(
        obj_scaled,
        grad_scaled,
        6,
        1500,
        seed=3,
        species=species,
        sigmas=sigmas,
    )
    stock_scaled = anneal.cluster_search(
        obj_scaled,
        grad_scaled,
        6,
        1500,
        seed=3,
        species=species,
        sigmas=sigmas,
        length_scale=scale,
        energy_scale=escale,
    )
    assert stock_scaled["merge_radius"] == pytest.approx(scale * stock_unit["merge_radius"])
    assert stock_scaled["escape_threshold"] == pytest.approx(
        escale * stock_unit["escape_threshold"]
    )
    assert stock_scaled["mean_step"] == pytest.approx(scale * stock_unit["mean_step"])
    assert stock_unscaled_on_scaled["merge_radius"] == pytest.approx(stock_unit["merge_radius"])
    assert stock_unscaled_on_scaled["escape_threshold"] == pytest.approx(
        stock_unit["escape_threshold"]
    )
    assert stock_scaled["best_energy"] == pytest.approx(
        escale * stock_unit["best_energy"], rel=1e-6, abs=1e-6
    )
    assert np.allclose(
        _sorted_pair_distances(stock_scaled["best"]),
        scale * _sorted_pair_distances(stock_unit["best"]),
        rtol=1e-4,
        atol=1e-4,
    )
    # Without scales, tiny reduced steps leave the 8x cluster stuck above the scaled minimum.
    assert stock_scaled["best_energy"] < stock_unscaled_on_scaled["best_energy"] - 1.0

    # Stock rigid=True path: centres and merge_radius scale by `scale`, energies and
    # escape_threshold scale by `escale`, and Rodrigues vectors remain dimensionless.
    tip = anneal.GminTip4p(2)

    def rigid_unit_obj(x: np.ndarray) -> float:
        return float(tip.eval(x))

    def rigid_unit_grad(x: np.ndarray) -> np.ndarray:
        return np.asarray(tip.grad(x), dtype=np.float64)

    def _unscale_rigid(x: np.ndarray) -> np.ndarray:
        y = np.array(x, dtype=np.float64, copy=True)
        y[:6] /= scale
        return y

    def rigid_scaled_obj(x: np.ndarray) -> float:
        return escale * float(tip.eval(_unscale_rigid(x)))

    def rigid_scaled_grad(x: np.ndarray) -> np.ndarray:
        g = np.asarray(tip.grad(_unscale_rigid(x)), dtype=np.float64)
        out = np.empty_like(g)
        out[:6] = (escale / scale) * g[:6]
        out[6:] = escale * g[6:]
        return out

    rigid_u = anneal.cluster_search(
        rigid_unit_obj,
        rigid_unit_grad,
        2,
        300,
        seed=5,
        rigid=True,
    )
    rigid_unscaled_on_scaled = anneal.cluster_search(
        rigid_scaled_obj,
        rigid_scaled_grad,
        2,
        300,
        seed=5,
        rigid=True,
    )
    rigid_s = anneal.cluster_search(
        rigid_scaled_obj,
        rigid_scaled_grad,
        2,
        300,
        seed=5,
        rigid=True,
        length_scale=scale,
        energy_scale=escale,
    )
    assert rigid_s["merge_radius"] == pytest.approx(scale * rigid_u["merge_radius"])
    assert rigid_s["escape_threshold"] == pytest.approx(escale * rigid_u["escape_threshold"])
    assert rigid_s["mean_step"] == pytest.approx(scale * rigid_u["mean_step"])
    assert rigid_unscaled_on_scaled["merge_radius"] == pytest.approx(rigid_u["merge_radius"])
    assert rigid_unscaled_on_scaled["escape_threshold"] == pytest.approx(
        rigid_u["escape_threshold"]
    )
    assert rigid_s["best_energy"] == pytest.approx(
        escale * rigid_u["best_energy"], rel=1e-5, abs=1e-5
    )
    assert "rigid_path" in rigid_s
    assert "rigid_path" in rigid_u
    assert np.allclose(
        _sorted_pair_distances(rigid_s["best"][:6]),
        scale * _sorted_pair_distances(rigid_u["best"][:6]),
        rtol=1e-4,
        atol=1e-4,
    )


def test_cluster_search_invalid_stock_inputs_and_docstring():
    lj4 = anneal.PairPotential.lennard_jones(4)
    with pytest.raises(ValueError, match="species length"):
        anneal.cluster_search(lj4, None, 4, 50, species=[1, 2])
    with pytest.raises(ValueError, match="sigmas length"):
        anneal.cluster_search(lj4, None, 4, 50, species=[1, 1, 2, 2], sigmas=[1.0, 1.0])
    with pytest.raises(ValueError, match="sigmas must be finite and positive"):
        anneal.cluster_search(lj4, None, 4, 50, species=[1, 1, 2, 2], sigmas=[1.0, 0.0, 1.0, 1.0])

    out = anneal._core.cluster_search(lj4, None, 4, 120, seed=1)
    assert len(out) == 37
    rigid_out = anneal._core.cluster_search(
        anneal.GminTip4p(2), None, 2, 40, seed=1, rigid=True
    )
    assert "rigid_path" in rigid_out
    rigid_path_keys = set(rigid_out["rigid_path"].keys())
    assert rigid_path_keys == {
        "shell",
        "archive",
        "recorded",
        "withhold_nonfinite",
        "withhold_insane",
        "withhold_overlap",
        "withhold_gradient",
    }

    repo_root = Path(__file__).resolve().parents[1]
    py_rs = (repo_root / "src" / "python.rs").read_text(encoding="utf-8")
    ras_fn_match = re.search(
        r"#\[cfg\(feature = \"graphkey\"\)\]\s*fn cluster_archive_search.*?\n\}",
        py_rs,
        re.S,
    )
    assert ras_fn_match is not None, "could not locate cluster_archive_search in src/python.rs"
    ras_keys = set(
        re.findall(r'dict\.set_item\(\s*"([^"]+)"', ras_fn_match.group(0))
    )
    assert len(ras_keys) == 14

    try:
        ras_out = anneal._core.cluster_search(lj4, None, 4, 200, seed=1, ras=True)
    except ValueError as exc:
        assert str(exc) == "ras=True requires building with the graphkey feature"
    else:
        assert set(ras_out.keys()) == ras_keys

    core_doc = anneal._core.cluster_search.__doc__ or ""
    wrap_doc = anneal.cluster_search.__doc__ or ""
    assert core_doc, "anneal._core.cluster_search.__doc__ must be populated"
    assert wrap_doc, "anneal.cluster_search.__doc__ must be populated"

    for key in sorted(set(out.keys()) | set(rigid_out.keys()) | rigid_path_keys | ras_keys):
        assert f"`{key}`" in core_doc, (
            f"anneal._core.cluster_search.__doc__ missing result key {key!r}"
        )
        assert f"``{key}``" in wrap_doc, (
            f"anneal.cluster_search.__doc__ missing result key {key!r}"
        )

    for param in inspect.signature(anneal._core.cluster_search).parameters:
        assert re.search(rf"\b{re.escape(param)}\b", core_doc), (
            f"anneal._core.cluster_search.__doc__ missing parameter {param!r}"
        )
        assert re.search(rf"\b{re.escape(param)}\b", wrap_doc), (
            f"anneal.cluster_search.__doc__ missing parameter {param!r}"
        )

    for doc_name, doc in (
        ("anneal._core.cluster_search.__doc__", core_doc),
        ("anneal.cluster_search.__doc__", wrap_doc),
    ):
        assert "Ignored once" not in doc, f"stale scaling claim in {doc_name}"
        assert "Ignored when" not in doc, f"stale scaling claim in {doc_name}"
        assert "at energy scale one" not in doc, f"stale groups scale claim in {doc_name}"
        for expected in (
            "recommended_with_scales",
            "for_cluster_with_scales",
            "with_species",
            "length_scale",
            "energy_scale",
        ):
            assert expected in doc, f"{doc_name} missing scaling detail {expected!r}"


_STRING_ALTS = (
    "off",
    "on",
    "lbfgs",
    "tric",
    "auto",
    "atomic",
    "lean",
    "wales_doye",
    "distances",
    "q4q6",
    "soap",
    "uniform",
    "posterior",
    "recognition",
    "tabu",
    "fraction",
    "shells",
    "both",
    "shipped",
    "cyclic",
    "reversible",
    "flexible",
    "independent",
    "non_reversible",
    "lean_burst",
    "measure",
    "inversion",
    "relative",
    "fixed",
)


def _none_candidates(field: str, n: int) -> list[object]:
    if field in {"target_energy", "call_floor"}:
        return [-1.5, 0.4]
    if field == "pair_range":
        return [(4.0, 1.2)]
    if field == "species":
        return [[1] * n]
    if field == "species_sigma":
        return [[1.1] * n]
    if field == "frozen":
        return [[False] * n]
    if field == "call_floor_elements":
        return [[6] * n]
    if field == "active_region":
        return [([0], 1)]
    if field == "two_phase":
        return [("relative", 0.66, 0.4)]
    if field == "hmc":
        return ["identity"]
    if field == "reoccupy":
        return ["lennard_jones"]
    if field == "continuous_symmetry":
        return [("inversion", 4)]
    if field == "surfaces":
        return [[("relative", 0.66, 0.2)]]
    return [True, 1, 0.4, "on"]


def _nondefault_candidates(field: str, current: object, n: int) -> list[object]:
    if isinstance(current, bool):
        return [not current]
    if isinstance(current, int):
        return [current + 1, current + 3, current - 1 if current else 2]
    if isinstance(current, float):
        # A bound such as (0, 1) rejects a larger value and accepts a
        # smaller one. Try both directions.
        if current:
            return [current * 0.5, current * 1.25, current + 0.25]
        return [0.4, 0.5, 1.25]
    if field == "stall_count":
        return ["longer", "empty_funnel", "step"]
    if field == "gradient_free_climb":
        return ["enter", "yield", "fallthrough"]
    if field == "plateau_climb":
        return ["follow", "directed"]
    if isinstance(current, str):
        return [item for item in _STRING_ALTS if item != current]
    if current is None:
        return _none_candidates(field, n)
    if field == "surfaces":
        return [[("relative", 0.66, 0.4)], []]
    if field == "species":
        return [[2] * n, [1, 2] + [1] * (n - 2)]
    if field == "species_sigma":
        return [[1.2] * n]
    if field == "frozen":
        return [[True] + [False] * (n - 1)]
    if field == "call_floor_elements":
        return [[8] * n]
    if field == "active_region":
        return [([1, 2], 2)]
    if field == "continuous_symmetry":
        return [("inversion", 7), ("measure", 20)]
    if field == "two_phase":
        return [("fixed", 1.1, 0.2, 0.1, True), ("relative", 0.4, 0.2)]
    if field == "hmc":
        return [{"metric": "identity", "warmup_hops": 4, "max_depth": 2}]
    if field == "reoccupy":
        return [{"kind": "lennard_jones", "patience": 3}]
    if field == "pair_range":
        return [(3.5, 1.1), (5.0, 1.4)]
    if isinstance(current, (list, tuple)) and current and isinstance(current[0], (int, float)):
        bumped = list(current)
        bumped[0] = current[0] + (1 if isinstance(current[0], int) else 0.25)
        return [bumped]
    if isinstance(current, dict):
        return []
    return []


def _set_nondefault(cfg: anneal.Config, field: str, current: object) -> bool:
    """Store a legal value other than ``current`` and read it back.

    The first success returns.
    ``stall_count``, ``gradient_free_climb`` and ``plateau_climb`` are the
    exception: each candidate is stored and read back, so a first-success
    return cannot skip a later name.
    """
    candidates = _nondefault_candidates(field, current, cfg.n_points)
    if field in {"stall_count", "gradient_free_climb", "plateau_climb"}:
        seen = []
        for cand in candidates:
            setattr(cfg, field, cand)
            got = getattr(cfg, field)
            if got != cand:
                return False
            seen.append(got)
        return seen == list(candidates)

    for cand in candidates:
        try:
            setattr(cfg, field, cand)
        except (TypeError, ValueError):
            continue
        got = getattr(cfg, field)
        if got == current:
            continue
        try:
            setattr(cfg, field, got)
        except (TypeError, ValueError, AttributeError):
            continue
        again = getattr(cfg, field)
        if again != got:
            continue
        return True
    return False


def test_stall_count_round_trips_every_choice_and_rejects_unknown_names():
    cfg = anneal.Config.with_scales(13, 1.0, 1.0)
    assert cfg.stall_count == "empty_funnel"
    for name in ("union", "longer", "empty_funnel", "step"):
        cfg.stall_count = name
        assert cfg.stall_count == name
    cfg.stall_count = "union"
    for bad in ("", "Union", "longer ", "shelf", "merge"):
        with pytest.raises(anneal.InvalidArgumentError, match="stall_count"):
            cfg.stall_count = bad
        assert cfg.stall_count == "union"
    for bad in (1, None, b"union", ["union"]):
        with pytest.raises(TypeError):
            cfg.stall_count = bad
        assert cfg.stall_count == "union"


def test_gradient_free_climb_round_trips_every_choice_and_rejects_unknown_names():
    cfg = anneal.Config.with_scales(13, 1.0, 1.0)
    assert cfg.gradient_free_climb == "fallthrough"
    for name in ("fallthrough", "enter", "yield"):
        cfg.gradient_free_climb = name
        assert cfg.gradient_free_climb == name
    cfg.gradient_free_climb = "enter"
    for bad in ("", "Enter", "yield ", "hold", "skip"):
        with pytest.raises(anneal.InvalidArgumentError, match="gradient_free_climb"):
            cfg.gradient_free_climb = bad
        assert cfg.gradient_free_climb == "enter"
    for bad in (1, None, b"enter", ["enter"]):
        with pytest.raises(TypeError):
            cfg.gradient_free_climb = bad
        assert cfg.gradient_free_climb == "enter"


def test_plateau_climb_round_trips_every_choice_and_rejects_unknown_names():
    cfg = anneal.Config.with_scales(13, 1.0, 1.0)
    assert cfg.plateau_climb == "directed"
    for name in ("directed", "follow"):
        cfg.plateau_climb = name
        assert cfg.plateau_climb == name
    cfg.plateau_climb = "follow"
    for bad in ("", "Follow", "directed ", "plateau", "leave"):
        with pytest.raises(anneal.InvalidArgumentError, match="plateau_climb"):
            cfg.plateau_climb = bad
        assert cfg.plateau_climb == "follow"
    for bad in (1, None, b"follow", ["follow"]):
        with pytest.raises(TypeError):
            cfg.plateau_climb = bad
        assert cfg.plateau_climb == "follow"


def test_config_exposes_every_rust_struct_field():
    repo_root = Path(__file__).resolve().parents[1]
    cfg_rs = (repo_root / "src" / "methods" / "cluster_hopping" / "config.rs").read_text(
        encoding="utf-8"
    )
    match = re.search(r"pub struct Config \{(.*?)\n\}", cfg_rs, re.S)
    assert match is not None, "could not locate `pub struct Config` in config.rs"
    rust_fields = set(re.findall(r"^\s*pub (\w+)\s*:", match.group(1), re.M))
    assert len(rust_fields) >= 171

    py_getters: set[str] = set()
    py_setters: set[str] = set()
    for name, member in inspect.getmembers(anneal.Config):
        if name.startswith("_") or not inspect.isdatadescriptor(member):
            continue
        py_getters.add(name)
        if getattr(member, "__set__", None) is not None:
            # PyO3 emits getset_descriptor for all #[getter] properties; probe writability below.
            py_setters.add(name)

    missing_getters = sorted(rust_fields - py_getters)
    assert not missing_getters, f"anneal.Config is missing Rust Config getters: {missing_getters}"

    # Every mutable Rust field accepts a value other than the one it already
    # holds, reads that value back, and restores. Geometry changes must use
    # with_rigid_bodies().
    cfg = anneal.Config.recommended_with_scales(13, 2.0, 3.0)
    before = cfg.resolved_json()
    read_only: set[str] = set()
    stuck: list[str] = []
    for field in sorted(rust_fields):
        val = getattr(cfg, field)
        try:
            setattr(cfg, field, val)
        except AttributeError:
            read_only.add(field)
            continue
        placed = _set_nondefault(cfg, field, val)
        setattr(cfg, field, val)
        if not placed:
            stuck.append(f"{field}={val!r}")
    assert read_only == {"n_points", "rigid_body_geometry"}
    assert not stuck, "no non-default value stuck for:\n" + "\n".join(stuck)
    assert cfg.resolved_json() == before


def test_config_structured_fields_roundtrip_and_execute():
    # 1. surfaces & two_phase
    cfg = anneal.Config.recommended_with_scales(13, 2.0, 3.0)
    assert cfg.surfaces == [
        {
            "kind": "relative",
            "cutoff": 0.7,
            "beta": pytest.approx(3.0 / 16.0),
            "mu": 0.0,
            "anisotropic": False,
        }
    ]
    assert cfg.two_phase is None
    cfg.two_phase = ("fixed", 2.4, 1.5, 0.25, True)
    assert cfg.two_phase == {
        "kind": "fixed",
        "cutoff": 2.4,
        "beta": 1.5,
        "mu": 0.25,
        "anisotropic": True,
    }
    cfg.two_phase = {"cutoff": {"Relative": 0.68}, "beta": 0.9}
    assert cfg.two_phase == {
        "kind": "relative",
        "cutoff": 0.68,
        "beta": 0.9,
        "mu": 0.0,
        "anisotropic": False,
    }
    cfg.surfaces = [("relative", 0.72, 0.5), cfg.two_phase]
    assert len(cfg.surfaces) == 2
    assert cfg.surfaces[0]["cutoff"] == pytest.approx(0.72)
    cfg.two_phase = None
    assert cfg.two_phase is None

    with pytest.raises(ValueError, match="cutoff"):
        cfg.two_phase = ("relative", -0.5, 1.0)

    # 2. rigid_body_geometry & with_rigid_bodies
    tip_cfg = anneal.Config.for_tip4p(4)
    geom = tip_cfg.rigid_body_geometry
    assert geom is not None
    assert geom["species"] == [8, 1, 1]
    assert len(geom["sites"]) == 3
    assert geom["bonds"] == [[0, 1], [0, 2]]

    custom_rigid = anneal.Config.recommended(3).with_rigid_bodies(
        [[0.0, 0.0, 0.0], [0.0, 0.75, 0.58], [0.0, -0.75, 0.58]],
        [8, 1, 1],
    )
    assert custom_rigid.rigid_body is True
    assert custom_rigid.rigid_body_geometry is not None
    assert custom_rigid.rigid_body_geometry["species"] == [8, 1, 1]
    assert custom_rigid.rigid_body_geometry["bonds"] == []
    bonded_rigid = anneal.Config.recommended(3).with_rigid_bodies(
        [[0.0, 0.0, 0.0], [0.0, 0.75, 0.58], [0.0, -0.75, 0.58]],
        [8, 1, 1],
        bonds=[[2, 0], [0, 1]],
    )
    assert bonded_rigid.rigid_body_geometry is not None
    assert bonded_rigid.rigid_body_geometry["bonds"] == [[0, 1], [0, 2]]
    with pytest.raises(ValueError, match="no hub"):
        anneal.Config.recommended(3).with_rigid_bodies(
            [[0.0, 0.0, 0.0], [0.0, 0.75, 0.58], [0.0, -0.75, 0.58]],
            [8, 1, 1],
            bonds=[[1, 2]],
        )
    with pytest.raises(AttributeError, match="not writable"):
        custom_rigid.rigid_body_geometry = None
    with pytest.raises(AttributeError, match="not writable"):
        anneal.Config.recommended(3).rigid_body_geometry = geom

    # 3. reoccupy
    rcfg = anneal.Config.recommended(4)
    assert rcfg.reoccupy is None
    rcfg.reoccupy = "lennard_jones"
    assert rcfg.reoccupy is not None
    assert rcfg.reoccupy["n_points"] == 4
    assert rcfg.reoccupy["kind"] == "lennard_jones"
    rcfg.reoccupy = {
        "kind": ("morse", 6.0),
        "patience": 2,
        "relax_steps": 80,
        "max_moves": 8,
    }
    assert rcfg.reoccupy["kind"] == ("morse", 6.0)
    assert rcfg.reoccupy["patience"] == 2
    rcfg.reoccupy = rcfg.reoccupy
    assert rcfg.reoccupy["relax_steps"] == 80
    with pytest.raises(
        ValueError,
        match=r"reoccupy n_points 5 must match parent Config n_points 4",
    ):
        rcfg.reoccupy = {"n_points": 5}

    lj4 = anneal.PairPotential.lennard_jones(4)
    rcfg.reoccupy = "lennard_jones"
    rcfg.reoccupy_interval = 20
    reocc_out = anneal.cluster_search(lj4, None, 4, 150, seed=3, config=rcfg)
    assert math.isfinite(reocc_out["best_energy"])
    rcfg.reoccupy = None
    assert rcfg.reoccupy is None

    # 4. hmc
    hcfg = anneal.Config.for_cluster(4)
    assert hcfg.hmc is None
    hcfg.hmc = "model_hessian"
    assert hcfg.hmc == {
        "n_points": 4,
        "metric": "model_hessian",
        "warmup_hops": 150,
        "max_depth": 5,
        "target_accept": 0.8,
        "control_step": 0.38,
        "target_reach": None,
        "drift_period": 64,
        "trajectory_temperature": None,
    }
    hcfg.hmc = {
        "metric": "identity",
        "warmup_hops": 10,
        "max_depth": 3,
        "target_accept": 0.75,
        "control_step": 0.3,
        "target_reach": 0.6,
        "drift_period": 16,
        "trajectory_temperature": 0.05,
    }
    assert hcfg.hmc["metric"] == "identity"
    assert hcfg.hmc["max_depth"] == 3
    assert hcfg.hmc["target_reach"] == pytest.approx(0.6)
    assert hcfg.hmc["trajectory_temperature"] == pytest.approx(0.05)
    hcfg.hmc = hcfg.hmc
    with pytest.raises(
        ValueError,
        match=r"hmc n_points 5 must match parent Config n_points 4",
    ):
        hcfg.hmc = {"n_points": 5}
    hmc_out = anneal.cluster_search(lj4, None, 4, 160, seed=5, config=hcfg)
    assert math.isfinite(hmc_out["best_energy"])
    hcfg.hmc = None
    assert hcfg.hmc is None

    with pytest.raises(ValueError, match="hmc"):
        hcfg.hmc = "unknown_metric"
