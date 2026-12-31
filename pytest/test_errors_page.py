# Copyright (c) anneal developers
"""The table of errors in the reference agrees with the docstrings and the calls."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import numpy as np
import pytest
from test_input_checks import DRIVERS, HIGH, HUGE, LOW, NAN, call, f, g

import anneal
import anneal._core as core

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/orgmode/reference/presets-and-advanced.org"
ROW = re.compile(r"^\| =([\w.]+)= +\| (.*?) *\|$", re.M)
BUILTIN = {error.__name__: error for error in (IndexError, MemoryError, OSError, RuntimeError)}

# Finite sides make a box, but a search cannot use a width that overflows.
TOO_WIDE = core.PyObjective(
    f, core.make_bounds(np.array([-1.0, -1e308]), np.array([1.0, 1e308])), grad_fn=g
)
TOO_MANY = {
    "additive_independence": {"max_fevals": HUGE},
    # The covariance of this many axes passes the address space.
    "amsa_optimize": {"low": np.full(4_000_000, -1.0), "high": np.ones(4_000_000)},
    "box_ensemble_optimize": {"budget": HUGE, "replicas": HUGE},
    "ensemble_optimize": {"budget": HUGE, "replicas": HUGE},
    "global_optimize": {"budget": HUGE, "replicas": HUGE},
    "low_discrepancy_points": {"n": HUGE},
    "pilot_draws_qmc": {"n": HUGE},
    "qmc_best1bin_scout": {"max_evals": HUGE, "population_size": HUGE},
    "qmc_gsa_global_search": {"max_evals": HUGE, "n_chains": HUGE},
    "qmc_polish": {"n_starts": HUGE},
    "qmc_trust_region_poll": {"max_evals": HUGE, "points_per_level": HUGE},
    "run": {"n_epochs": HUGE},
    "run_hmc": {"n_epochs": HUGE},
    "run_qmc": {"n_starts": HUGE},
    "shifted_qmc_polish": {"n_starts": HUGE},
}
NO_ARGUMENT_ERROR = {"estimate_gle_omega0", "low_discrepancy_points"}


def table():
    return {
        name: set(re.findall(r"=(\w+)=", raises)) for name, raises in ROW.findall(PAGE.read_text())
    }


def lookup(name):
    found = core
    for part in name.split("."):
        found = getattr(found, part)
    return found


def named(doc):
    """The errors in the paragraph of a docstring that starts with "Raises"."""
    raises = [part for part in (doc or "").split("\n\n") if part.lstrip().startswith("Raises ")]
    return set(re.findall(r"`(\w+Error)`", " ".join(raises)))


def documented():
    """Every public call whose docstring names an error."""
    found = {}
    for name, value in vars(core).items():
        if name.startswith("_"):
            continue
        if inspect.isbuiltin(value) or inspect.isclass(value):
            found[name] = named(value.__doc__)
        if inspect.isclass(value):
            for method in vars(value):
                member = getattr(value, method)
                if not method.startswith("_") and callable(member):
                    found[f"{name}.{method}"] = named(member.__doc__)
    return {name: errors for name, errors in found.items() if errors}


def bad_number(name):
    parameters = inspect.signature(getattr(core, name)).parameters
    for zero in ("max_evals", "max_fevals", "budget"):
        if zero in parameters:
            return {zero: 0}
    return {"t_init": NAN} if name == "run_hmc" else {"step0": NAN}


def calls():
    """One call for each error in the table."""

    def quiet(x):
        return f(x), g(x)

    found = {}
    for name in DRIVERS:
        found[name, "BoundsError"] = lambda name=name: call(name, low=HIGH, high=LOW)
        if name not in NO_ARGUMENT_ERROR:
            found[name, "InvalidArgumentError"] = lambda name=name: call(name, **bad_number(name))
    for name in (name for name in table() if name.endswith("_objective")):
        found[name, "BoundsError"] = lambda name=name: call(name, objective=TOO_WIDE)
        found[name, "InvalidArgumentError"] = lambda name=name: call(name, **bad_number(name))
    for name, extra in TOO_MANY.items():
        for form in (name, f"{name}_objective"):
            if hasattr(core, form) and form != "global_optimize_objective":
                found[form, "MemoryError"] = lambda form=form, extra=extra: call(form, **extra)

    for name in ("energy_ohh", "rigid_from_ohh"):
        found[name, "InvalidArgumentError"] = lambda name=name: lookup(name)(np.zeros(5))
    for name in ("block_from_interleaved_gmin", "interleaved_gmin_from_block"):
        found[name, "InvalidArgumentError"] = lambda name=name: lookup(name)(np.zeros(5))
    for name in table():
        if not name.startswith("Config."):
            continue
        method = lookup(name)
        if name.endswith("_molecular"):
            found[name, "InvalidArgumentError"] = lambda m=method: m([8, 1, 1], [[0, 2, 1]])
        elif name.endswith("_json"):
            found[name, "ConfigError"] = lambda m=method: m("{")
            found[name, "RemovedConfigKeyError"] = lambda m=method: m('{"ring": {"reseed_hops": 1}}')
        elif name.endswith("_toml"):
            found[name, "ConfigError"] = lambda m=method: m("[")
            found[name, "RemovedConfigKeyError"] = lambda m=method: m("[ring]\nreseed_hops = 1\n")
        else:
            found[name, "InvalidArgumentError"] = lambda m=method: m(1)
            found[name, "MemoryError"] = lambda m=method: m(10**15)

    atoms = [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
    bias = core.BasinBias(2)
    found |= {
        ("cluster_search", "InvalidArgumentError"): lambda: core.cluster_search(f, g, 1, 9),
        ("cluster_search", "MemoryError"): lambda: core.cluster_search(f, g, 10**14, 9),
        ("cluster_search", "NoFiniteStartError"): lambda: core.cluster_search(
            lambda x: NAN, g, 3, 9
        ),
        ("make_bounds", "BoundsError"): lambda: core.make_bounds(HIGH, LOW),
        ("osa_acceptance_rate", "InvalidArgumentError"): lambda: call(
            "osa_acceptance_rate", sigma=NAN
        ),
        ("pilot_draws_qmc", "MemoryError"): lambda: core.pilot_draws_qmc(HUGE),
        ("quench", "InvalidArgumentError"): lambda: core.quench(quiet, np.zeros(6), NAN),
        ("decaf_atom_classes", "InvalidArgumentError"): lambda: core.decaf_atom_classes(
            atoms, n_max=0
        ),
        ("decaf_atom_classes", "MemoryError"): lambda: core.decaf_atom_classes(atoms, n_max=HUGE),
        ("landfold", "InvalidArgumentError"): lambda: core.landfold(np.full((30, 3), NAN)),
        ("landfold_book", "InvalidArgumentError"): lambda: core.landfold_book([]),
        ("landfold_book", "OSError"): lambda: core.landfold_book(["no such file.min"]),
        ("BasinBias", "InvalidArgumentError"): lambda: core.BasinBias(1),
        ("BasinBias.potential", "InvalidArgumentError"): lambda: bias.potential(np.zeros(5)),
        ("BasinBias.deposit", "InvalidArgumentError"): lambda: bias.deposit(np.zeros(6), NAN),
        ("BasinBias.well_depth", "IndexError"): lambda: bias.well_depth(3),
        ("Ledger.stop_below", "InvalidArgumentError"): lambda: core.Ledger(9).stop_below(NAN),
    }
    return found


CALLS = calls()
# A build either has the feature or not, and no input reaches a broken invariant.
NOT_PROVOKED = {("cluster_search", "FeatureUnavailableError"), ("quench", "RuntimeError")}


def test_the_table_names_the_errors_of_the_docstrings():
    assert table() == documented()


def test_every_error_of_the_table_has_a_call():
    listed = {(name, error) for name, errors in table().items() for error in errors}
    assert listed - NOT_PROVOKED == set(CALLS)


@pytest.mark.parametrize("name, error", sorted(CALLS))
def test_the_call_raises_the_error(name, error):
    expected = BUILTIN.get(error) or getattr(anneal, error)
    with pytest.raises(expected) as raised:
        CALLS[name, error]()
    assert type(raised.value) is expected or error == "OSError"
