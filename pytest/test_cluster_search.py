# Copyright (c) anneal developers
"""Pytest for Config, Ledger, and cluster_search on the pyo3 surface."""

import numpy as np
import pytest

from anneal import Config, Ledger, cluster_search

CHARGE_KEYS = (
    "screen", "full", "check", "closure", "quench", "settle", "lattice", "reoccupy", "probe",
)


def _named_charges(split: dict) -> int:
    return sum(split[key] for key in CHARGE_KEYS)


def _internal_charges(split: dict) -> int:
    """Charges that do not enter the Python objective."""
    return split["lattice"] + split["reoccupy"] + split["quench"] + split["settle"]


def lj_energy(x: np.ndarray) -> float:
    p = np.asarray(x, dtype=np.float64).reshape(-1, 3)
    d = p[:, None, :] - p[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", d, d)
    iu = np.triu_indices(len(p), 1)
    inv6 = (1.0 / r2[iu]) ** 3
    return float(4.0 * np.sum(inv6 * inv6 - inv6))


def lj_grad(x: np.ndarray) -> np.ndarray:
    p = np.asarray(x, dtype=np.float64).reshape(-1, 3)
    d = p[:, None, :] - p[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", d, d)
    np.fill_diagonal(r2, np.inf)
    inv2 = 1.0 / r2
    inv6 = inv2**3
    coef = 24.0 * inv2 * (2.0 * inv6 * inv6 - inv6)
    g = np.einsum("ij,ijk->ik", coef, d)
    return np.asarray(g.reshape(-1), dtype=np.float64)


def test_config_recommended_and_for_cluster():
    rec = Config.recommended(38)
    base = Config.for_cluster(38)
    comm = Config.communicating(38)
    assert rec.n_points == 38
    assert base.n_points == 38
    # Lean burst is the library at every size. A named reseed is not
    # installed at 38 atoms.
    assert rec.burst_moves
    assert Config.recommended(75).burst_moves
    assert rec.allocate_moves
    assert rec.depth_reward
    assert rec.tabu_on_stall
    assert rec.shared_visit_policy == "tabu"
    assert rec.orbit_complete_on_new
    assert rec.calibrated_screen
    assert rec.finish_improving
    assert base.finish_improving
    assert not rec.rigid_body
    assert not base.burst_moves
    assert not base.allocate_moves
    assert not base.depth_reward
    assert not base.tabu_on_stall
    assert not comm.burst_moves
    assert comm.allocate_moves
    assert not comm.depth_reward
    assert comm.orbit_complete_on_new
    assert comm.shared_visit_policy == "recognition"
    assert rec.shared_visit_policy == "tabu"


def test_config_rejects_tiny_n():
    with pytest.raises(ValueError, match="at least 2"):
        Config.recommended(1)
    with pytest.raises(ValueError, match="at least 2"):
        Config.for_cluster(1)


def test_ledger_budget():
    led = Ledger(4000)
    assert led.budget == 4000
    assert led.spent == 0
    assert led.remaining == 4000
    assert led.best == float("inf")


def test_cluster_search_returns_best_energy_and_hops():
    n = 4
    out = cluster_search(lj_energy, lj_grad, n, 800, seed=0, recommended=True)
    assert "best" in out
    assert "best_energy" in out
    assert "hops" in out
    assert "solved" not in out
    assert np.asarray(out["best"]).shape == (3 * n,)
    assert np.isfinite(out["best_energy"])
    assert out["hops"] > 0


def test_cluster_search_for_cluster_flag():
    out = cluster_search(lj_energy, lj_grad, 4, 400, seed=1, recommended=False)
    assert np.isfinite(out["best_energy"])
    assert out["hops"] > 0


def test_cluster_search_rejects_bad_n_and_budget():
    with pytest.raises(ValueError, match="at least 2"):
        cluster_search(lj_energy, lj_grad, 1, 100, seed=0)
    with pytest.raises(ValueError, match="positive"):
        cluster_search(lj_energy, lj_grad, 4, 0, seed=0)


def test_cluster_search_start_kwarg():
    import inspect

    from anneal._core import cluster_search as core_cluster_search

    if "start" not in inspect.signature(core_cluster_search).parameters:
        pytest.skip("rebuild the extension for cluster_search start=")
    n = 4
    start = np.array(
        [0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1],
        dtype=np.float64,
    )
    out = cluster_search(lj_energy, lj_grad, n, 200, seed=0, start=start)
    assert np.asarray(out["best"]).shape == (3 * n,)
    assert np.isfinite(out["best_energy"])


WATER_SITES = np.array(
    [[0.0, 0.0, -0.0656], [0.0, 0.757, 0.5205], [0.0, -0.757, 0.5205]],
    dtype=np.float64,
)


def rigid_energy_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
    """LJ on the centres at sigma 3 plus a quadratic pull on the rotations."""
    x = np.asarray(x, dtype=np.float64)
    half = x.size // 2
    centres = x[:half] / 3.0
    energy = lj_energy(centres) + 0.05 * float(np.dot(x[half:], x[half:]))
    grad = np.concatenate([-lj_grad(centres) / 3.0, 0.1 * x[half:]])
    return energy, grad


def test_tip4p_configs_are_rigid():
    comm = Config.communicating_tip4p(10)
    rec = Config.recommended_tip4p(10)
    assert comm.rigid_body and rec.rigid_body
    assert comm.n_points == 10
    assert comm.calibrated_screen
    assert comm.shared_visit_policy == "recognition"
    atomic = Config.recommended(10)
    assert atomic.depth_reward and atomic.tabu_on_stall
    assert not rec.depth_reward and not rec.tabu_on_stall
    assert not comm.orbit_complete_on_new
    with pytest.raises(ValueError, match="at least 2"):
        Config.communicating_tip4p(1)


@pytest.mark.parametrize("preset", ["communicating", "recommended", "base"])
def test_cluster_search_water_sites(preset):
    n = 3
    start = np.concatenate(
        [np.array([0.0, 0.0, 0.0, 3.4, 0.0, 0.0, 0.0, 3.4, 0.0]), np.full(3 * n, 0.3)]
    )
    out = cluster_search(
        lambda x: rigid_energy_grad(x)[0],
        lambda x: rigid_energy_grad(x)[1],
        n,
        600,
        seed=0,
        communicating=preset == "communicating",
        recommended=preset == "recommended",
        start=start,
        water_sites=WATER_SITES,
    )
    assert np.asarray(out["best"]).shape == (6 * n,)
    assert out["best_energy"] <= rigid_energy_grad(start)[0]
    assert out["best_energy"] == pytest.approx(rigid_energy_grad(out["best"])[0])


def test_cluster_search_water_sites_is_quiet_and_reports_the_walks(capfd):
    n = 3
    start = np.concatenate(
        [np.array([0.0, 0.0, 0.0, 3.4, 0.0, 0.0, 0.0, 3.4, 0.0]), np.full(3 * n, 0.3)]
    )
    capfd.readouterr()
    out = cluster_search(
        lambda x: rigid_energy_grad(x)[0],
        lambda x: rigid_energy_grad(x)[1],
        n,
        600,
        seed=0,
        start=start,
        water_sites=WATER_SITES,
    )
    captured = capfd.readouterr()
    assert captured.err == ""
    assert set(out["rigid_path"]) == {
        "shell",
        "archive",
        "recorded",
        "withhold_nonfinite",
        "withhold_insane",
        "withhold_overlap",
        "withhold_gradient",
    }


def test_cluster_search_rigid_path_on_early_stop_and_none_for_atomic():
    n = 3
    start = np.concatenate(
        [np.array([0.0, 0.0, 0.0, 3.4, 0.0, 0.0, 0.0, 3.4, 0.0]), np.full(3 * n, 0.3)]
    )
    expected_keys = {
        "shell",
        "archive",
        "recorded",
        "withhold_nonfinite",
        "withhold_insane",
        "withhold_overlap",
        "withhold_gradient",
    }

    early_budget = cluster_search(
        lambda x: rigid_energy_grad(x)[0],
        lambda x: rigid_energy_grad(x)[1],
        n,
        1,
        seed=0,
        start=start,
        water_sites=WATER_SITES,
    )
    assert early_budget["hops"] == 0
    assert set(early_budget["rigid_path"]) == expected_keys

    early_target = cluster_search(
        lambda x: rigid_energy_grad(x)[0],
        lambda x: rigid_energy_grad(x)[1],
        n,
        600,
        seed=0,
        start=start,
        water_sites=WATER_SITES,
        target=1.0e6,
    )
    assert early_target["hops"] == 0
    assert set(early_target["rigid_path"]) == expected_keys

    rigid_flag = cluster_search(
        lambda x: rigid_energy_grad(x)[0],
        lambda x: rigid_energy_grad(x)[1],
        n,
        1,
        seed=0,
        start=start,
        rigid=True,
    )
    assert rigid_flag["hops"] == 0
    assert set(rigid_flag["rigid_path"]) == expected_keys

    atomic = cluster_search(lj_energy, lj_grad, n, 1, seed=0)
    assert atomic["hops"] == 0
    assert atomic.get("rigid_path") is None
    assert "rigid_path" not in atomic

    atomic_full = cluster_search(lj_energy, lj_grad, n, 200, seed=0)
    assert atomic_full["hops"] > 0
    assert atomic_full.get("rigid_path") is None
    assert "rigid_path" not in atomic_full


def test_cluster_search_water_sites_validation():
    f = lambda x: rigid_energy_grad(x)[0]  # noqa: E731
    g = lambda x: rigid_energy_grad(x)[1]  # noqa: E731
    start = np.zeros(12)
    with pytest.raises(ValueError, match="needs a start"):
        cluster_search(f, g, 2, 100, water_sites=WATER_SITES)
    with pytest.raises(ValueError, match="6\\*n"):
        cluster_search(f, g, 2, 100, start=np.zeros(6), water_sites=WATER_SITES)
    with pytest.raises(ValueError, match="must be 9"):
        cluster_search(f, g, 2, 100, start=start, water_sites=np.zeros(6))
    with pytest.raises(ValueError, match="excludes"):
        cluster_search(f, g, 2, 100, start=start, water_sites=WATER_SITES, derived=True)
    with pytest.raises(ValueError, match="excludes"):
        cluster_search(f, g, 2, 100, start=start, water_sites=WATER_SITES, rigid=True)
    with pytest.raises(ValueError, match="excludes"):
        cluster_search(
            f, g, 2, 100, start=start, water_sites=WATER_SITES, species=[1, 2]
        )
    with pytest.raises(ValueError, match="needs water_sites"):
        cluster_search(f, g, 2, 100, start=start, bonds=[[0, 1], [0, 2]])
    with pytest.raises(ValueError, match="no hub"):
        cluster_search(
            f, g, 2, 100, start=start, water_sites=WATER_SITES, bonds=[[1, 2]]
        )


def test_cluster_search_custom_bonds():
    n = 2
    start = np.concatenate(
        [np.array([0.0, 0.0, 0.0, 3.4, 0.0, 0.0]), np.full(3 * n, 0.3)]
    )
    out = cluster_search(
        lambda x: rigid_energy_grad(x)[0],
        lambda x: rigid_energy_grad(x)[1],
        n,
        600,
        seed=0,
        recommended=False,
        start=start,
        water_sites=WATER_SITES,
        bonds=[[0, 1], [1, 2]],
    )
    assert np.asarray(out["best"]).shape == (6 * n,)
    assert out["best_energy"] <= rigid_energy_grad(start)[0]
    assert out["best_energy"] == pytest.approx(rigid_energy_grad(out["best"])[0])


def test_cluster_search_ras_flag_exists_and_recommended_defaults():
    import inspect

    from anneal._core import cluster_search as core_cluster_search

    sig = inspect.signature(core_cluster_search)
    ras = sig.parameters["ras"]
    assert ras.default is False
    assert ras.kind is inspect.Parameter.KEYWORD_ONLY

    rec = Config.recommended(38)
    assert rec.burst_moves
    assert Config.recommended(75).burst_moves
    assert rec.allocate_moves
    assert rec.depth_reward
    assert rec.tabu_on_stall

    out = cluster_search(lj_energy, lj_grad, 4, 800, seed=0, recommended=True)
    assert "best_energy" in out
    assert "hops" in out
    assert "charged" not in out
    assert "floors" not in out
    assert "returned" not in out
    assert "events" not in out


def test_cluster_search_species_and_rigid_charts():
    n = 4
    species = [1, 1, 2, 2]
    sigmas = [1.0, 1.0, 1.3, 1.3]
    out = cluster_search(
        lj_energy,
        lj_grad,
        n,
        200,
        seed=2,
        species=species,
        sigmas=sigmas,
        target=-0.5,
    )
    assert np.asarray(out["best"]).shape == (3 * n,)
    assert np.isfinite(out["best_energy"])

    def tip_energy(x):
        return float(np.sum(np.asarray(x, dtype=np.float64) ** 2))

    def tip_grad(x):
        return 2.0 * np.asarray(x, dtype=np.float64)

    rigid = cluster_search(
        tip_energy,
        tip_grad,
        2,
        120,
        seed=3,
        rigid=True,
        layout="block",
        target=1.0,
    )
    assert np.asarray(rigid["best"]).shape == (12,)
    assert np.isfinite(rigid["best_energy"])
    assert rigid["best_energy"] <= 1.0 + 1e-6


def test_cluster_search_ras_true_uses_archive_outcome():
    from anneal._core import cluster_search as core_cluster_search

    calls = {"energy": 0, "gradient": 0}

    def energy(x):
        calls["energy"] += 1
        return lj_energy(x)

    def gradient(x):
        calls["gradient"] += 1
        return lj_grad(x)

    try:
        out = core_cluster_search(energy, gradient, 4, 800, seed=0, ras=True)
    except ValueError as exc:
        assert "graphkey" in str(exc)
        return
    assert np.isfinite(out["best_energy"])
    assert np.asarray(out["best"]).shape == (12,)
    assert "charged" in out
    assert "floors" in out
    assert "returned" in out
    split = out["ledger"]
    callbacks = calls["energy"] + calls["gradient"]
    assert out["charged"] == split["spent"]
    assert _named_charges(split) == split["spent"]
    assert split["callbacks"] == callbacks
    assert (
        callbacks + _internal_charges(split) + split["probe_unbacked"]
        == split["spent"] + split["split_extras"]
    )
    assert split["split_extras"] > 0
    screened_out = out["ledger"]["screened_out"]
    assert (
        isinstance(screened_out, int)
        and 0 <= screened_out <= out["ledger"]["screen"]
    )
    assert out["branch_on_stall"] is False
    assert out["ledger"]["branch_draws"] == 0
    assert out["ledger"]["branch_spent"] == 0
    assert "events" in out
    assert "nve_unavailable" in out
    assert out["nve_unavailable"] is False
    assert out["charged"] > 0
    assert out["floors"] >= 1

    finite_gradients = 10
    gradient_calls = 0

    def failing_gradient(x):
        nonlocal gradient_calls
        gradient_calls += 1
        if gradient_calls > finite_gradients:
            return np.full_like(np.asarray(x, dtype=np.float64), np.nan)
        return lj_grad(x)

    confirmed = core_cluster_search(
        lj_energy, failing_gradient, 4, 300, seed=0, ras=True
    )
    assert confirmed["ledger"]["check"] > 0

    polished = core_cluster_search(lj_energy, lj_grad, 3, 50_000, seed=0, ras=True)
    polished_split = polished["ledger"]
    assert polished_split["full"] > 0
    assert _named_charges(polished_split) == polished_split["spent"]
    assert (
        polished_split["callbacks"]
        + _internal_charges(polished_split)
        + polished_split["probe_unbacked"]
        == polished_split["spent"] + polished_split["split_extras"]
    )


def _missing_archive(exc):
    return isinstance(exc, ValueError) and "graphkey" in str(exc)


def test_cluster_search_maps_a_non_finite_start_to_value_error():
    def energy(_x):
        return float("nan")

    def gradient(x):
        return np.zeros_like(np.asarray(x, dtype=np.float64))

    with pytest.raises(ValueError, match="no finite start"):
        cluster_search(energy, gradient, 4, 200, seed=0)

    # A build without archive search refuses ras before the objective runs.
    # With it, the same miss must be ValueError, not an abort.
    try:
        cluster_search(energy, gradient, 4, 200, seed=0, ras=True)
    except ValueError as exc:
        if _missing_archive(exc):
            pytest.skip("archive search is not in this build")
        assert "no finite start" in str(exc)
    else:
        raise AssertionError("archive search returned from an always-missing objective")


def test_archive_search_keyboard_interrupt_is_not_a_panic():
    calls = {"n": 0}

    def energy(_x):
        calls["n"] += 1
        raise KeyboardInterrupt

    def gradient(x):
        return lj_grad(x)

    # Budget below the gradient probe, so the first energy call is the
    # paired evaluation. An ending error there used to fail the charge
    # check before the interrupt was re-raised.
    try:
        cluster_search(energy, gradient, 4, 3, seed=0, ras=True)
    except KeyboardInterrupt:
        assert calls["n"] == 1
        return
    except ValueError as exc:
        if _missing_archive(exc):
            pytest.skip("archive search is not in this build")
        raise
    raise AssertionError("archive search returned after a keyboard interrupt")


def test_archive_search_callback_error_is_not_a_panic():
    calls = {"n": 0}

    def energy(_x):
        calls["n"] += 1
        raise SystemExit("callback failed")

    def gradient(x):
        return lj_grad(x)

    try:
        cluster_search(energy, gradient, 4, 3, seed=0, ras=True)
    except SystemExit as exc:
        assert "callback failed" in str(exc)
        assert calls["n"] == 1
        return
    except ValueError as exc:
        if _missing_archive(exc):
            pytest.skip("archive search is not in this build")
        raise
    raise AssertionError("archive search returned after an ending callback error")


@pytest.mark.parametrize("budget", [200, 50_003])
def test_archive_search_maps_a_non_finite_start_to_value_error(budget):
    def energy(_x):
        return float("nan")

    def gradient(x):
        return np.zeros_like(np.asarray(x, dtype=np.float64))

    # 200 leaves the short walk. The gradient probe spends three charges
    # before the archive walk, so 50003 leaves 50000 and takes the long walk.
    # Both must raise ValueError when every opening quench is missing.
    try:
        cluster_search(energy, gradient, 4, budget, seed=0, ras=True)
    except ValueError as exc:
        if _missing_archive(exc):
            pytest.skip("archive search is not in this build")
        assert "no finite start" in str(exc)
    else:
        raise AssertionError(
            f"archive search returned from an always-missing objective at budget {budget}"
        )


def test_cluster_search_ras_reports_nonzero_branch_counters():
    from anneal._core import cluster_search as core_cluster_search

    def energy(x):
        x = np.asarray(x, dtype=np.float64)
        return float(np.sum((x**2 - 1.0) ** 2))

    def gradient(x):
        x = np.asarray(x, dtype=np.float64)
        return 4.0 * x * (x**2 - 1.0)

    try:
        out = core_cluster_search(
            energy,
            gradient,
            3,
            50_000,
            seed=0,
            ras=True,
            branch_on_stall=True,
        )
    except ValueError as exc:
        assert "graphkey" in str(exc)
        return
    ledger = out["ledger"]
    assert out["branch_on_stall"] is True
    assert ledger["branch_draws"] > 0
    assert ledger["branch_spent"] > 0
    assert 0 < ledger["screened_out"] <= ledger["screen"]


@pytest.mark.parametrize("n", [13, 38, 75])
def test_ras_true_starts_where_the_normal_search_starts(n):
    from anneal._core import cluster_search as core_cluster_search

    seed = 5
    cfg = Config.recommended(n)
    start = np.asarray(cfg.search_start(seed))
    assert start.shape == (3 * n,)
    assert cfg.liquid_start_radius() == cfg.liquid_start_radius(n)
    reach = np.linalg.norm(start.reshape(-1, 3), axis=1).max()
    assert reach <= cfg.liquid_start_radius()

    for kwargs in ({"ras": True}, {"recommended": True}):
        seen = []

        def energy(x):
            seen.append(np.array(x, dtype=np.float64).tobytes())
            return lj_energy(x)

        def grad(x):
            seen.append(np.array(x, dtype=np.float64).tobytes())
            return lj_grad(x)

        core_cluster_search(energy, grad, n, 800, seed=seed, **kwargs)
        assert start.tobytes() in seen, kwargs


def flexible_water(x: np.ndarray, molecules: int):
    """Harmonic O-H and H-H springs and an O-O Lennard-Jones term, in eV and angstrom."""
    p = np.asarray(x, dtype=np.float64).reshape(-1, 3)
    energy = 0.0
    grad = np.zeros_like(p)

    def pair(i, j, e_de):
        nonlocal energy
        d = p[i] - p[j]
        r = float(np.linalg.norm(d))
        e, de = e_de(r)
        energy += e
        grad[i] += de * d / r
        grad[j] -= de * d / r

    def spring(k, r0):
        return lambda r: (0.5 * k * (r - r0) ** 2, k * (r - r0))

    def lj(r, sigma=3.15, eps=0.0067):
        s6 = (sigma / r) ** 6
        return 4 * eps * (s6 * s6 - s6), 4 * eps * (6 * s6 - 12 * s6 * s6) / r

    for m in range(molecules):
        o = 3 * m
        pair(o, o + 1, spring(45.0, 0.96))
        pair(o, o + 2, spring(45.0, 0.96))
        pair(o + 1, o + 2, spring(20.0, 1.52))
        for other in range(m + 1, molecules):
            pair(o, 3 * other, lj)
    return energy, grad.reshape(-1)


WATER_DIMER = np.array(
    [0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0,
     3.10, 0.15, 0.08, 3.98, 0.40, -0.05, 2.82, 1.05, 0.18]
)


@pytest.mark.parametrize("method", ["lbfgs", "tric"])
def test_quench_methods_reach_the_gate(method):
    from anneal import quench

    rng = np.random.default_rng(4)
    x0 = WATER_DIMER + rng.normal(scale=0.08, size=WATER_DIMER.size)
    out = quench(lambda x: flexible_water(x, 2), x0, 1e-3, method=method, species=[8, 1, 1] * 2)
    _, g = flexible_water(out["x"], 2)
    assert np.max(np.abs(g)) < 1e-3
    assert out["calls"] > 0


def test_quench_tric_needs_one_label_per_atom():
    from anneal import quench

    with pytest.raises(ValueError, match="species"):
        quench(lambda x: flexible_water(x, 2), WATER_DIMER, 1e-3, method="tric", species=[8, 1, 1])
    with pytest.raises(ValueError, match="method"):
        quench(lambda x: flexible_water(x, 2), WATER_DIMER, 1e-3, method="bfgs")


def test_cluster_search_splits_input_errors_from_invariant_failures():
    """Bad input stays ValueError. A kernel panic that is not a caller
    contract is RuntimeError."""
    lj4 = pytest.importorskip("anneal").PairPotential.lennard_jones(4)
    with pytest.raises(ValueError, match="free non-periodic"):
        cfg = Config.recommended(4)
        cfg.frozen = [True, False, False, False]
        cfg.continuous_symmetry = ("measure", 10)
        cluster_search(lj4, None, 4, 20, seed=1, config=cfg)
    with pytest.raises(ValueError, match="single chain"):
        cfg = Config.recommended(4)
        cfg.delayed_acceptance = True
        cfg.replicas = 2
        cluster_search(lj4, None, 4, 20, seed=1, config=cfg)
    with pytest.raises(ValueError, match="ira"):
        cfg = Config.recommended(4)
        cfg.shape_keyed = True
        cluster_search(lj4, None, 4, 20, seed=1, config=cfg)
    with pytest.raises(ValueError, match="at least one atom"):
        cluster_search(lj4, None, 4, 20, seed=1, groups=[])
    with pytest.raises(ValueError, match="at least one atom"):
        cluster_search(lj4, None, 4, 20, seed=1, groups=[[]])
    # The binding accepts this keying. The linked kernel was not built
    # with the spherical expansion, and it panics rather than invent one.
    with pytest.raises(RuntimeError, match="featomic"):
        cfg = Config.recommended(4)
        cfg.keying = "q4"
        cluster_search(lj4, None, 4, 20, seed=1, config=cfg)


def test_cluster_search_tric_local_step():
    def energy(x):
        return flexible_water(x, 2)[0]

    def grad(x):
        return flexible_water(x, 2)[1]

    kwargs = dict(start=WATER_DIMER, species=[8, 1, 1] * 2, groups=[[0, 1, 2], [3, 4, 5]], seed=2)
    lbfgs = cluster_search(energy, grad, 6, 600, local_step="lbfgs", **kwargs)
    tric = cluster_search(energy, grad, 6, 600, local_step="tric", **kwargs)
    assert (lbfgs["local_step"], tric["local_step"]) == ("lbfgs", "tric")
    assert lbfgs["quench_seconds"] is None
    assert np.isfinite(tric["best_energy"])
    assert tric["best_energy"] <= lbfgs["best_energy"] + 1e-3
    with pytest.raises(ValueError, match="groups"):
        cluster_search(energy, grad, 6, 600, start=WATER_DIMER, species=[8, 1, 1] * 2, local_step="tric")
    with pytest.raises(ValueError, match="auto"):
        cluster_search(energy, grad, 6, 600, local_step="bfgs", **kwargs)


def test_cluster_search_auto_quench_takes_tric_for_a_slow_gradient():
    import time

    def energy(x):
        return flexible_water(x, 2)[0]

    def search(pause):
        def grad(x):
            if pause:
                time.sleep(pause)
            return flexible_water(x, 2)[1]

        kwargs = dict(start=WATER_DIMER, species=[8, 1, 1] * 2, groups=[[0, 1, 2], [3, 4, 5]], seed=2)
        return cluster_search(energy, grad, 6, 150, **kwargs)

    # The rule compares two wall times of this host. An unoptimized build can
    # spend 6 ms on a step, so a fixed pause of 3 ms is slow on some hosts
    # only. Eight steps are slow on every host, with room for a step that takes
    # twice as long the next time.
    _, step = search(0.0)["quench_seconds"]
    out = search(8.0 * step)
    call, step = out["quench_seconds"]
    assert out["local_step"] == "tric", (call, step)
    assert call > step


def test_cluster_search_reports_where_the_budget_went():
    def energy(x):
        return flexible_water(x, 2)[0]

    def grad(x):
        return flexible_water(x, 2)[1]

    kwargs = dict(start=WATER_DIMER, species=[8, 1, 1] * 2, groups=[[0, 1, 2], [3, 4, 5]], seed=2)
    out = cluster_search(energy, grad, 6, 600, local_step="tric", **kwargs)
    split = out["ledger"]
    assert out["branch_on_stall"] is False
    assert set(split) == {
        "spent", "screen", "full", "check", "closure", "quench", "settle", "lattice",
        "reoccupy", "probe", "probe_unbacked", "callbacks", "split_extras", "quenches",
        "converged", "capped",
        "screened_out", "returned", "branch_draws", "branch_spent", "overlap_rejected", "basins",
    }
    for key in split:
        assert f"``{key}``" in (cluster_search.__doc__ or "")
    assert "``ledger``" in cluster_search.__doc__.split("Returns a dict with")[1]
    assert "``branch_on_stall``" in cluster_search.__doc__.split("Returns a dict with")[1]
    assert 0 < split["spent"] <= 600
    assert _named_charges(split) == split["spent"]
    assert (
        split["callbacks"] + _internal_charges(split) + split["probe_unbacked"]
        == split["spent"] + split["split_extras"]
    )
    assert split["quenches"] == split["converged"] + split["capped"] > 0
    assert split["basins"] >= 1
    assert out["hops"] >= split["screened_out"] + split["returned"]


def test_an_early_gradient_probe_charges_the_callbacks_it_made():
    import warnings

    def energy(x):
        return lj_energy(x)

    def gradient(x):
        raise RuntimeError("probe stopped")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = cluster_search(energy, gradient, 4, 8, seed=1)
    split = out["ledger"]
    # The first gradient callback raises. That is the only probe evaluation.
    assert split["probe"] == 1
    assert split["probe_unbacked"] == 0
    assert (
        split["callbacks"] + _internal_charges(split) + split["probe_unbacked"]
        == split["spent"] + split["split_extras"]
    )
