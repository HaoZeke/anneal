# Copyright (c) anneal developers
"""Leader atom classes compare across frames and join symmetric atoms."""

import numpy as np
import pytest

anneal = pytest.importorskip("anneal")


def _ethane():
    """Staggered ethane, exactly symmetric."""
    rows = [[0.0, 0.0, 0.765], [0.0, 0.0, -0.765]]
    for offset, z in ((0.0, 1.164), (60.0, -1.164)):
        for k in range(3):
            angle = np.radians(offset + 120.0 * k)
            rows.append([1.018 * np.cos(angle), 1.018 * np.sin(angle), z])
    return np.array(rows)


ETHANE = _ethane()
Z = [6, 6, 1, 1, 1, 1, 1, 1]


def test_symmetric_atoms_share_a_class_across_frames():
    moved = ETHANE @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + [4.0, -2.0, 1.0]
    out = anneal.leader_atom_classes([ETHANE, moved], Z, radius=1e-6)
    classes = out["classes"]
    assert classes.shape == (2, 8)
    np.testing.assert_array_equal(classes[0], classes[1])
    assert classes[0, 0] == classes[0, 1]
    assert len(set(classes[0, 2:])) == 1
    assert classes[0, 0] != classes[0, 2]
    assert out["leaders"] == 2


def test_default_radius_and_validation():
    out = anneal.leader_atom_classes([ETHANE], Z)
    assert out["radius"] > 1e-6
    assert out["leaders"] == 2
    with pytest.raises(ValueError):
        anneal.leader_atom_classes([ETHANE], Z[:3])
    with pytest.raises(ValueError):
        anneal.leader_atom_classes([], Z)
