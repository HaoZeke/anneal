# Copyright (c) anneal developers
"""The checks run in the Rust core, and Python keeps its error types and texts."""

from __future__ import annotations

import numpy as np
import pytest

import anneal
import anneal._core as core

NAN, INF = float("nan"), float("inf")
TOO_MANY = 10**14
BELOW_MACHINE = 2**63

# The settings by the range that a setter takes: what the refusal says, the
# values that it refuses, and the names.
RANGES = {
    "must be finite and positive": (
        (NAN, INF, 0.0, -1.0),
        """length_scale energy_scale neighbour_cutoff symmetrise_cutoff container min_separation
        group_cutoff covalent_cutoff bond_tolerance temperature merge_radius keying_sigma
        morphology_scale height_revisits quench_confidence record_gradient md_escape_dt
        md_escape_kinetic escape_epsilon escape_amplitude escape_stall_factor jump_step
        symmetry_tolerance symmetry_merge_radius call_floor""",
    ),
    "must be finite and non-negative": (
        (NAN, INF, -1.0),
        """bias_height incumbent_gap screen_margin answer_gradient surrogate_tolerance
        escape_overshoot""",
    ),
    "must be finite": ((NAN, INF, -INF), "target_energy"),
    "must be finite and strictly greater than 1": ((NAN, INF, 1.0, 0.5), "bias_gamma"),
    "must be finite and at least 1.0": ((NAN, INF, 0.5), "ladder_top"),
    "must lie in (0, 2)": ((NAN, 0.0, 2.0), "theta"),
    "must lie in (0, 1)": (
        (NAN, 0.0, 1.0),
        "calibrate_quantile angular_target ladder_target_accept",
    ),
    "must lie in (0, 1]": (
        (NAN, 0.0, 1.5),
        "diversity_floor flat_quantile symmetrise_core_fraction",
    ),
    "must lie in [0, 1]": (
        (NAN, -0.5, 1.5),
        "contextual_floor bayes_threshold bayes_exploration",
    ),
    "must be at least 1": (
        (0,),
        """basin_stride flat_sweep construct_width reoccupy_interval soft_modes soft_steps
        relax_steps md_escape_minima md_escape_max_steps escape_lanczos_steps escape_max_climb
        jump_steps path_images replicas swap_period ladder_window funnel_period
        superbasin_period max_hops""",
    ),
}
SETTINGS = [
    (name, value, f"{name} {says}")
    for says, (values, names) in RANGES.items()
    for name in names.split()
    for value in values
]

SURFACE = {"cutoff": ("relative", 0.7), "beta": 1.0}
LATTICE = {"n_points": 4}
HOP = {"n_points": 4}
PARTS = [
    ("species", [18], "species length 1 must match n_points = 4"),
    ("species_sigma", [1.0], "species_sigma length 1 must match n_points = 4"),
    ("species_sigma", [NAN] * 4, "species_sigma must be finite and positive"),
    ("frozen", [True], "frozen length 1 must match n_points = 4"),
    ("call_floor_elements", [18], "call_floor_elements length 1 must match n_points = 4"),
    ("active_region", ([4], 1), "active_region seed index out of range for n_points = 4"),
    ("pair_range", (NAN, 1.0), "pair_range reach must be finite and positive"),
    ("pair_range", (1.0, 0.0), "pair_range bond must be finite and positive"),
    ("pair_range", (1.0, 2.0), "pair_range reach must be at least bond"),
    (
        "two_phase",
        SURFACE | {"cutoff": ("fixed", NAN)},
        "two_phase cutoff must be finite and positive",
    ),
    ("two_phase", SURFACE | {"beta": -1.0}, "two_phase beta must be finite and non-negative"),
    ("surfaces", [SURFACE | {"mu": NAN}], "two_phase mu must be finite and non-negative"),
    ("reoccupy", LATTICE | {"kind": ("morse", NAN)}, "morse rho must be finite and positive"),
    ("reoccupy", LATTICE | {"patience": 0}, "reoccupy patience must be at least 1"),
    (
        "reoccupy",
        LATTICE | {"neighbour_cutoff": 0.0},
        "reoccupy neighbour_cutoff must be finite and positive",
    ),
    (
        "reoccupy",
        LATTICE | {"min_separation": -1.0},
        "reoccupy min_separation must be finite and non-negative",
    ),
    ("hmc", HOP | {"target_accept": 1.0}, "hmc target_accept must lie in (0, 1)"),
    ("hmc", HOP | {"control_step": NAN}, "hmc control_step must be finite and positive"),
    ("hmc", HOP | {"max_depth": 21}, "hmc max_depth must be at most 20"),
    ("hmc", HOP | {"max_depth": 0}, "hmc max_depth must be at least 1"),
    ("hmc", HOP | {"drift_period": 0}, "hmc drift_period must be at least 1"),
    ("hmc", HOP | {"target_reach": 0.0}, "hmc target_reach must be finite and positive"),
]


def energy(x):
    return float(np.sum(x**2))


def gradient(x):
    return 2.0 * x


def refused(call, message, kind=anneal.InvalidArgumentError):
    with pytest.raises(kind) as raised:
        call()
    assert type(raised.value) is kind
    assert str(raised.value) == message


@pytest.mark.parametrize("name, value, message", SETTINGS + PARTS)
def test_a_setter_refuses_the_value_and_keeps_the_old_one(name, value, message):
    cfg = anneal.Config.recommended(4)
    before = repr(getattr(cfg, name))
    refused(lambda: setattr(cfg, name, value), message)
    assert repr(getattr(cfg, name)) == before


@pytest.mark.parametrize(
    "preset", ["with_scales", "for_cluster_with_scales", "recommended_with_scales"]
)
@pytest.mark.parametrize("value", [NAN, INF, 0.0, -1.0])
def test_a_preset_refuses_its_scales(preset, value):
    build = getattr(anneal.Config, preset)
    refused(lambda: build(4, value, 1.0), "length_scale must be finite and positive")
    refused(lambda: build(4, 1.0, value), "energy_scale must be finite and positive")


def test_a_preset_refuses_its_other_arguments():
    cfg = anneal.Config.recommended(4)
    refused(
        lambda: anneal.Config.recommended_for_pair(4, "morse", NAN),
        "rho must be finite and positive",
    )
    refused(lambda: cfg.with_species([18]), "species length 1 must match n_points = 4")
    refused(
        lambda: cfg.with_species([18] * 4, [1.0]), "sigmas length 1 must match n_points = 4"
    )
    refused(
        lambda: cfg.with_species([18] * 4, [0.0] * 4), "sigmas must be finite and positive"
    )


SEARCHES = [
    ({"n": 1}, "n must be at least 2"),
    ({"budget": 0}, "budget must be positive"),
    ({"length_scale": NAN}, "length_scale must be finite and positive"),
    ({"energy_scale": 0.0}, "energy_scale must be finite and positive"),
    ({"species": [18]}, "species length 1 must match n (4)"),
    ({"species": [18] * 4, "sigmas": [1.0]}, "sigmas length 1 must match n (4)"),
    ({"species": [18] * 4, "sigmas": [NAN] * 4}, "sigmas must be finite and positive"),
    ({"start": np.zeros(5)}, "start length 5 must be 3*n = 12"),
    ({"start": np.zeros(5), "rigid": True}, "start length 5 must be 6*n = 24"),
    ({"target": INF}, "target must be finite"),
    ({"config": anneal.Config.recommended(4), "budget": 0}, "budget must be positive"),
    (
        {"config": anneal.Config.recommended(4), "start": np.zeros(5)},
        "start length 5 must be 3*n = 12",
    ),
]


@pytest.mark.parametrize("arguments, message", SEARCHES)
def test_a_search_refuses_the_argument_before_the_first_call(arguments, message):
    def never(_):
        raise AssertionError("the search called the objective")

    given = {"n": 4, "budget": 50} | arguments
    refused(lambda: core.cluster_search(never, never, **given), message)


def test_the_potentials_refuse_their_arguments():
    pair, binary, gupta = core.PairPotential, core.BinaryLennardJones, core.Gupta
    two = "needs at least two"
    refused(lambda: pair.lennard_jones(1), f"a pair potential {two} points")
    refused(lambda: pair.morse(4, NAN), "rho must be finite and positive")
    refused(lambda: binary(0, 1), f"a binary cluster {two} atoms")
    refused(
        lambda: binary(2, 2, epsilon_aa=NAN), "Lennard-Jones parameters must be finite and positive"
    )
    refused(lambda: gupta.zinc(1), f"a Gupta cluster {two} atoms")
    refused(
        lambda: gupta.elements([1, 2]),
        "Gupta.elements labels must be COPPER_Z (29) or GOLD_Z (79)",
    )
    refused(
        lambda: pair.lennard_jones(4).value_and_gradient(np.zeros(5)),
        "PairPotential requires a vector of length 12, got 5",
    )


@pytest.mark.parametrize(
    "build",
    [
        core.PairPotential.lennard_jones,
        core.SuttonChen.sc_12_6,
        core.Gupta.zinc,
        core.Tip4pCluster,
        core.GminTip4p,
        lambda n: core.BinaryLennardJones(n, 0),
    ],
)
def test_a_potential_of_too_many_points_is_an_exception(build):
    with pytest.raises(MemoryError):
        build(TOO_MANY)
    with pytest.raises(anneal.InvalidArgumentError):
        build(BELOW_MACHINE)


@pytest.mark.parametrize(
    "preset, message",
    [
        (anneal.Boltzmann(t_init=INF), "t_init must be positive and finite"),
        (anneal.Boltzmann(sigma=INF), "sigma must be positive and finite"),
        (anneal.Fast(t_init=NAN), "t_init must be positive and finite"),
        (anneal.Fast(gamma=0.0), "gamma must be positive and finite"),
        (anneal.Gsa(t_init=0.0, q_v=5.0), "t_init must be positive and finite"),
        (anneal.Gsa(q_v=3.0), "q_v must lie in (1, 3) and q_a must be finite"),
        (anneal.Gsa(q_a=NAN), "q_v must lie in (1, 3) and q_a must be finite"),
    ],
)
def test_a_device_run_refuses_its_preset(preset, message):
    device = pytest.importorskip("anneal.device")
    box = -np.ones(2), np.ones(2)
    refused(lambda: device.run_device(energy, *box, preset, n_epochs=2, steps_per_epoch=2), message)


@pytest.mark.parametrize(
    "epochs, steps, message",
    [
        (0, 2, "n_epochs, steps_per_epoch and n_chains must be positive"),
        (2, 0, "n_epochs, steps_per_epoch and n_chains must be positive"),
        (2**40, 2**40, "evaluation count overflows usize"),
    ],
)
def test_a_device_run_refuses_its_counts(epochs, steps, message):
    device = pytest.importorskip("anneal.device")
    box = -np.ones(2), np.ones(2)
    counts = {"n_epochs": epochs, "steps_per_epoch": steps}
    refused(lambda: device.run_device(energy, *box, anneal.Fast(), **counts), message)
