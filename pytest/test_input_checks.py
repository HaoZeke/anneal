# Copyright (c) anneal developers
"""A bad box, start, number or count raises an error that ``except Exception``
catches.

The Rust core refuses each of them with an error value. Before it did, a panic
reached Python as ``PanicException``, a ``BaseException``, and an allocation
that no machine can give aborted the interpreter.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

import anneal
import anneal._core as core

STUB = Path(__file__).resolve().parents[1] / "python/anneal/_core.pyi"
NAN, INF = float("nan"), float("inf")
HUGE = 2**63
LOW = np.full(2, -1.0)
HIGH = np.ones(2)


def f(x):
    return float(np.sum(np.asarray(x) ** 2))


def g(x):
    return 2.0 * np.asarray(x)


REQUIRED = {
    "obj_fn": f,
    "grad_fn": g,
    "preset": core.Boltzmann(),
    "budget": 40,
    "max_fevals": 40,
    "max_evals": 40,
    "n_epochs": 2,
    "steps_per_epoch": 2,
    "n_starts": 2,
    "max_fevals_per_start": 8,
    "x0": np.zeros(2),
    "center": np.zeros(2),
    "n": 3,
    "low": LOW,
    "high": HIGH,
    "objective": core.PyObjective(f, core.make_bounds(LOW, HIGH), grad_fn=g),
    "delta": 1.0,
    "temp": 1.0,
    "sigma": 1.0,
}
# Their arguments are not a search box, or have checks and tests of their own.
OTHER = {
    "cluster_search",
    "decaf_atom_classes",
    "energy_hits",
    "landfold",
    "landfold_book",
    "make_bounds",
    "quench",
    "recommend_target_n",
}


def parameters(name):
    return inspect.signature(getattr(core, name)).parameters


def call(name, **extra):
    kwargs = {
        parameter.name: REQUIRED[parameter.name]
        for parameter in parameters(name).values()
        if parameter.default is inspect.Parameter.empty
    }
    if name == "box_ensemble_optimize":
        kwargs["grad_fn"] = g
    if name == "osa_acceptance_rate":
        kwargs["trials"] = 1
    if "langevin_steps" in parameters(name) and any(k.startswith("langevin") for k in extra):
        kwargs.update(grad_fn=g, escape="langevin")
    if "langevin_friction" in extra:
        kwargs["langevin_noise"] = "white"
    kwargs.update(extra)
    return getattr(core, name)(**kwargs)


def scalars(kind):
    """Every parameter that the stubs annotate as ``kind``, optional or not."""
    found = []
    for node in ast.parse(STUB.read_text()).body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        if node.name in OTHER:
            continue
        for argument in node.args.args + node.args.kwonlyargs:
            if ast.unparse(argument.annotation) in (kind, f"{kind} | None"):
                found.append((node.name, argument.arg))
    return found


DRIVERS = sorted(
    name
    for name in dir(core)
    if inspect.isbuiltin(getattr(core, name))
    and not name.startswith("_")
    and name not in OTHER
    and {"low", "high"} <= set(parameters(name))
)
STARTS = sorted(
    (name, key)
    for name in dir(core)
    if inspect.isbuiltin(getattr(core, name)) and not name.startswith("_") and name not in OTHER
    for key in ("x0", "center")
    if key in parameters(name)
)
FLOATS = scalars("float")
# An infinite temperature accepts every move and an infinite threshold never
# or always rejects, so the rate exists.
INFINITE = {("osa_acceptance_rate", "temp", INF)} | {
    ("osa_acceptance_rate", "c_star", value) for value in (INF, -INF)
}
COUNTS = [pair for pair in scalars("int") if pair[1] not in ("seed", "skip")]

BAD_BOXES = {
    "inverted": (HIGH, LOW, "less than"),
    "nan": (np.array([NAN, -1.0]), HIGH, "finite"),
    "infinite": (LOW, np.array([1.0, INF]), "finite"),
    "both sides infinite": (np.array([-INF, -1.0]), np.array([INF, 1.0]), "finite"),
    "width overflows": (np.array([-1e308, -1.0]), np.array([1e308, 1.0]), "finite"),
    "uneven": (LOW, np.ones(3), "same length"),
    "empty": (np.zeros(0), np.zeros(0), "at least one dimension"),
}


def test_the_sweeps_reach_the_calls_that_used_to_panic():
    assert len(DRIVERS) >= 21
    assert {
        ("polish", "step0"),
        ("run_hmc", "epsilon"),
        ("gle_langevin", "omega0"),
        ("gle_langevin_preconditioned_objective", "dt"),
        ("additive_independence", "local_frac"),
        ("ensemble_optimize", "langevin_friction"),
        ("global_optimize", "noise_sigma"),
    } <= set(FLOATS)
    assert ("additive_independence", "degree") in COUNTS


@pytest.mark.parametrize("name", DRIVERS)
def test_a_good_box_is_accepted(name):
    call(name)


@pytest.mark.parametrize("name", DRIVERS)
@pytest.mark.parametrize("case", BAD_BOXES)
def test_a_bad_box_raises_bounds_error(name, case):
    low, high, message = BAD_BOXES[case]
    with pytest.raises(anneal.BoundsError, match=message):
        call(name, low=low, high=high)


@pytest.mark.parametrize("name, key", STARTS)
@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_a_start_that_is_not_finite_raises(name, key, bad):
    with pytest.raises(anneal.InvalidArgumentError, match="finite"):
        call(name, **{key: np.array([0.0, bad])})


@pytest.mark.parametrize("name, key", STARTS)
def test_a_start_of_another_length_raises(name, key):
    with pytest.raises(anneal.InvalidArgumentError, match="length"):
        call(name, **{key: np.zeros(3)})


@pytest.mark.parametrize("name, parameter", FLOATS)
@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_a_number_that_is_not_finite_raises(name, parameter, value):
    if (name, parameter, value) in INFINITE:
        assert 0.0 <= call(name, **{parameter: value})[0] <= 1.0
        return
    with pytest.raises(anneal.InvalidArgumentError):
        call(name, **{parameter: value})


@pytest.mark.parametrize("name, parameter", FLOATS)
@pytest.mark.parametrize("value", [-1.0, 0.0, 5e-324, 1e308])
def test_no_finite_number_panics(name, parameter, value):
    try:
        call(name, **{parameter: value})
    except anneal.AnnealError:
        pass


@pytest.mark.parametrize("name, parameter", COUNTS)
def test_a_count_of_zero_does_not_panic(name, parameter):
    try:
        call(name, **{parameter: 0})
    except anneal.AnnealError:
        pass


@pytest.mark.parametrize(
    "name, extra",
    [
        ("additive_independence", {"max_fevals": HUGE, "n_pilot": HUGE}),
        ("additive_independence", {"max_fevals": 2 * HUGE - 1, "degree": HUGE}),
        ("additive_independence", {"grid_m": HUGE}),
        ("low_discrepancy_points", {"n": HUGE}),
        ("pilot_draws_qmc", {"n": HUGE}),
        ("qmc_polish", {"n_starts": HUGE}),
        ("qmc_polish_objective", {"n_starts": HUGE}),
        ("shifted_qmc_polish", {"n_starts": HUGE}),
        ("shifted_qmc_polish", {"n_replicates": HUGE}),
        ("qmc_best1bin_scout", {"max_evals": HUGE, "population_size": HUGE}),
        ("qmc_gsa_global_search", {"max_evals": HUGE, "n_chains": HUGE}),
        ("box_ensemble_optimize", {"budget": HUGE, "replicas": HUGE}),
        ("ensemble_optimize", {"budget": HUGE, "replicas": HUGE}),
        ("global_optimize", {"budget": HUGE, "replicas": HUGE}),
        ("run_qmc", {"n_starts": HUGE}),
    ],
    ids=str,
)
def test_a_count_no_machine_can_hold_is_a_memory_error(name, extra):
    with pytest.raises(MemoryError, match="too large"):
        call(name, **extra)


@pytest.mark.parametrize("name", ["run", "run_qmc"])
def test_a_long_schedule_under_a_cap_runs(name):
    calls = []

    def counted(x):
        calls.append(1)
        return f(x)

    call(name, obj_fn=counted, n_epochs=HUGE, max_evals=5)
    assert 0 < len(calls) <= 5


@pytest.mark.parametrize("groups", [[[0, 2, 1]], [[2, 1, 0]], [[0, 0, 1]], [[]], [[0, 1, 3]]])
@pytest.mark.parametrize("preset", ["for_molecular", "recommended_molecular"])
def test_molecule_groups_out_of_order_raise(preset, groups):
    with pytest.raises(anneal.InvalidArgumentError, match="group"):
        getattr(anneal.Config, preset)([8, 1, 1], groups)
    with pytest.raises(anneal.InvalidArgumentError, match="group"):
        anneal.cluster_search(f, g, 3, 50, species=[8, 1, 1], groups=groups)


@pytest.mark.parametrize("energy", [NAN, INF, -INF])
def test_a_ledger_threshold_that_is_not_finite_raises(energy):
    ledger = anneal.Ledger(10)
    ledger.stop_below(-1.0)
    with pytest.raises(anneal.InvalidArgumentError, match="energy"):
        ledger.stop_below(energy)
    assert ledger.target == -1.0


@pytest.mark.parametrize("size", [0, 5, 7])
def test_a_basin_bias_refuses_a_state_of_another_length(size):
    bias = anneal.BasinBias(2)
    with pytest.raises(anneal.InvalidArgumentError, match="length"):
        bias.potential(np.zeros(size))
    with pytest.raises(anneal.InvalidArgumentError, match="length"):
        bias.deposit(np.zeros(size), 1.0)
    assert bias.n_basins == 0


@pytest.mark.parametrize("value", [NAN, INF])
def test_a_basin_bias_refuses_a_number_that_is_not_finite(value):
    for parameter in ("merge_radius", "w0", "gamma"):
        with pytest.raises(anneal.InvalidArgumentError, match="finite"):
            anneal.BasinBias(2, **{parameter: value})
    bias = anneal.BasinBias(2)
    with pytest.raises(anneal.InvalidArgumentError, match="temp"):
        bias.deposit(np.zeros(6), value)
    with pytest.raises(anneal.InvalidArgumentError, match="merge_radius"):
        bias.merge_radius = value
    with pytest.raises(anneal.InvalidArgumentError):
        bias.height = value


@pytest.mark.parametrize("method, species", [("lbfgs", None), ("tric", [1, 1])])
@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_a_quench_refuses_what_is_not_finite(method, species, bad):
    def fg(x):
        return f(x), g(x)

    start = np.arange(6.0)
    with pytest.raises(anneal.InvalidArgumentError, match="gtol"):
        core.quench(fg, start, bad, method=method, species=species)
    start[2] = bad
    with pytest.raises(anneal.InvalidArgumentError, match="finite"):
        core.quench(fg, start, 1e-6, method=method, species=species)


@pytest.mark.parametrize("parameter", ["sigma", "sigma_low"])
@pytest.mark.parametrize("value", [NAN, INF, -1.0, 0.0])
def test_landfold_refuses_a_sigma_it_cannot_use(parameter, value):
    rows = np.random.default_rng(0).normal(size=(30, 3))
    with pytest.raises(anneal.InvalidArgumentError, match="sigma"):
        core.landfold(rows, landmarks=10, iterations=2, grid=8, **{parameter: value})


def test_decaf_refuses_a_descriptor_it_cannot_build():
    frames = [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
    with pytest.raises(anneal.InvalidArgumentError, match="n_max"):
        anneal.decaf_atom_classes(frames, n_max=0)
    for huge in ({"n_max": HUGE}, {"l_max": HUGE}):
        with pytest.raises(MemoryError, match="too large"):
            anneal.decaf_atom_classes(frames, **huge)


@pytest.mark.parametrize("replicas", [1, 2])
def test_global_optimize_starts_where_it_is_told(replicas):
    """The start reached no replica when there was more than one."""
    start = np.array([0.123456789, -0.987654321])
    seen = []

    def watched(x):
        seen.append(np.array(x))
        return f(x)

    core.global_optimize(watched, LOW, HIGH, 200, x0=start, replicas=replicas)
    assert any(np.array_equal(x, start) for x in seen)


@pytest.mark.parametrize(
    "built",
    [
        "for_tip4p(3)",
        "recommended_tip4p(3)",
        "communicating_tip4p(3)",
        "recommended(5)",
        "derived(5)",
        "communicating(5)",
        "for_cluster(5)",
        "with_scales(5, 2.5, 0.5)",
        "recommended_for_pair(5, 'morse', rho=14.0)",
        "for_tip4p(3).with_dual_orbit_core()",
    ],
)
def test_the_repr_of_a_config_is_the_call_that_built_it(built):
    config = eval(f"anneal.Config.{built}")
    assert repr(config).replace('"', "'") == f"Config.{built}"
    assert repr(config.copy()) == repr(config)
