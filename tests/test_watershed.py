import numpy as np
import pytest
from skimage.draw import disk

from tumor_cellularity.watershed import count_instances, dcw_full, dcw_labels


def field(centers, radius=8, size=128):
    m = np.zeros((size, size), np.float32)
    for c in centers:
        m[disk(c, radius, shape=m.shape)] = 1
    return m


def test_cellularity_of_separate_nuclei():
    tumor, normal = field([(20, 20), (20, 80), (80, 20)]), field([(80, 80)])
    r = dcw_full(tumor, tumor + normal, np.zeros_like(tumor), rule=("fixed", 10), global_mode=True)
    assert (r["n"], r["nt"]) == (4, 3)
    assert r["tc"] == pytest.approx(75.0)


def test_touching_nuclei_are_split():
    pair = field([(60, 50), (60, 64)]) > 0
    assert count_instances(pair, np.zeros(pair.shape), r=5) == 2


def test_empty_field_gives_zero():
    z = np.zeros((64, 64), np.float32)
    assert dcw_full(z, z, z)["tc"] == 0.0


@pytest.mark.parametrize("density, radius", [(0.0, 15), (0.5, 9), (1.0, 3)])
def test_adaptive_radius_shrinks_with_density(density, radius):
    omega = np.ones((32, 32), bool)
    _, _, rmap = dcw_labels(omega, np.zeros((32, 32)), np.full((32, 32), density), ("adaptive", 3, 15))
    assert set(np.unique(rmap)) == {radius}
