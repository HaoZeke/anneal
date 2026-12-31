# Copyright (c) anneal developers
"""Typed exceptions, the checked Bounds constructor and Config queries."""

import numpy as np
import pytest

import anneal


def test_exceptions_subclass_value_error():
    for name in (
        "AnnealError",
        "InvalidArgumentError",
        "BoundsError",
        "ConfigError",
        "RemovedConfigKeyError",
        "NoFiniteStartError",
        "FeatureUnavailableError",
    ):
        cls = getattr(anneal, name)
        assert issubclass(cls, ValueError)
        assert issubclass(cls, anneal.AnnealError)
    assert issubclass(anneal.BoundsError, anneal.InvalidArgumentError)
    assert issubclass(anneal.RemovedConfigKeyError, anneal.ConfigError)


def test_bounds_constructor_refuses_an_inverted_pair():
    with pytest.raises(anneal.BoundsError):
        anneal.Bounds(np.array([1.0]), np.array([0.0]))
    with pytest.raises(anneal.BoundsError):
        anneal.Bounds(np.array([0.0]), np.array([1.0, 2.0]))
    with pytest.raises(anneal.BoundsError):
        anneal.Bounds(np.array([0.0]), np.array([1.0]), slack=-1.0)
    box = anneal.Bounds(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    assert isinstance(box, anneal.Bounds)
    assert box.dims == 2


@pytest.mark.parametrize(
    "low, high, slack, message",
    [
        ([0.0], [np.inf], 1e-6, "finite"),
        ([-np.inf], [1.0], 1e-6, "finite"),
        ([], [], 1e-6, "at least one dimension"),
        ([0.0], [1.0], np.inf, "slack"),
    ],
)
def test_bounds_constructor_refuses_a_box_that_is_empty_or_not_finite(low, high, slack, message):
    with pytest.raises(anneal.BoundsError, match=message):
        anneal.Bounds(np.array(low), np.array(high), slack)


def test_a_potential_whose_box_overflows_raises_bounds_error():
    pot = anneal.BinaryLennardJones(2, 2, sigma_aa=1e308, sigma_ab=1e308, sigma_bb=1e308)
    with pytest.raises(anneal.BoundsError, match="finite"):
        _ = pot.bounds
    with pytest.raises(anneal.BoundsError, match="finite"):
        pot.to_objective()


def test_config_reports_its_fields():
    cfg = anneal.Config.recommended(4)
    names = anneal.Config.field_names()
    data = cfg.to_dict()
    assert "n_points" in names
    assert list(data) == names
    assert data["n_points"] == 4
    assert "schema" not in data


def test_removed_config_key_is_named():
    with pytest.raises(anneal.ConfigError) as caught:
        anneal.Config.validate_json("{")
    assert caught.value.key == "<json>"


def test_ledger_lists_quench_boundaries():
    assert anneal.Ledger(3).quench_boundaries == []


def test_huge_cluster_is_refused():
    with pytest.raises((anneal.InvalidArgumentError, MemoryError)):
        anneal.Config.recommended(2**62)


def test_nonfinite_step_is_an_invalid_argument():
    low = -np.ones(2)
    high = np.ones(2)

    def f(x):
        return float(np.sum(np.asarray(x) ** 2))

    with pytest.raises(anneal.InvalidArgumentError, match="step0"):
        anneal.polish(f, lambda x: 2.0 * np.asarray(x), low, high, np.zeros(2), step0=float("nan"))
