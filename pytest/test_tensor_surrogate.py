# Copyright (c) anneal developers
"""Standalone tests for the pure-Python additive tensor surrogate."""

import numpy as np

from experiments.tensor_surrogate import AdditiveSurrogate


def test_additive_surrogate_recovers_separable_minimum():
    rng = np.random.default_rng(5)
    dim = 3
    low = np.full(dim, -2.0)
    high = np.full(dim, 2.0)
    X = rng.uniform(low, high, size=(400, dim))
    y = np.sum(X**2, axis=1)
    surr = AdditiveSurrogate.from_points(X, y, low, high, degree=6)
    samples = surr.sample(64, 0.05, rng)
    assert float(np.median(np.abs(samples))) < 0.5
    assert surr.pilot_work_units() == 0.0


def test_additive_surrogate_fit_default_pilot_scales_without_dim_blowup():
    rng = np.random.default_rng(13)
    dim = 64
    low = np.full(dim, -1.0)
    high = np.full(dim, 1.0)
    calls = [0]

    def fn(x):
        calls[0] += 1
        return float(np.sum(x[:4] ** 2))

    surr = AdditiveSurrogate.fit(fn, low, high, dim, degree=6, rng=rng)
    assert calls[0] == 256
    assert surr.coeffs.shape == (dim, 6)
    assert np.all(np.isfinite(surr.coeffs))


def test_additive_surrogate_high_dim_underdetermined_degrades_gracefully():
    """High-dimensional underdetermined pilots (d=34134) never fail or allocate dense O(n*d*p)."""
    rng = np.random.default_rng(11)
    dim = 34134
    low = np.full(dim, -1.0)
    high = np.full(dim, 1.0)
    X = rng.uniform(low, high, size=(32, dim))
    y = np.sum(X[:, :8] ** 2, axis=1)
    y[0] = float("nan")
    surr = AdditiveSurrogate.from_points(X, y, low, high, degree=8)
    assert surr.coeffs.shape == (dim, 8)
    assert np.all(np.isfinite(surr.coeffs))
    draws = surr.sample(4, 1.0, rng, grid_m=17)
    assert draws.shape == (4, dim)
    assert np.all(np.isfinite(draws))
    assert np.all(draws >= low) and np.all(draws <= high)

    flat = AdditiveSurrogate.from_points(
        X[:4], np.array([1.0, np.inf, np.nan, 2.0]), low, high, degree=8
    )
    assert np.all(flat.coeffs == 0.0)
    assert np.isfinite(flat.intercept)
