import numpy as np
import pytest

from shape_descriptors import nearest_brute, nearest_kdtree
from shape_descriptors import neighbors


@pytest.fixture
def clouds():
    rng = np.random.default_rng(0)
    return rng.normal(size=(3000, 3)), rng.normal(size=(2000, 3))


def test_kdtree_matches_brute_force(clouds):
    query, reference = clouds
    d_brute, i_brute = nearest_brute(query, reference)
    d_tree, i_tree = nearest_kdtree(query, reference)
    np.testing.assert_array_equal(i_tree, i_brute)
    np.testing.assert_allclose(d_tree, d_brute, rtol=1e-12, atol=0)


def test_brute_force_chunking_is_seamless(clouds, monkeypatch):
    query, reference = clouds
    expected = nearest_brute(query, reference)
    monkeypatch.setattr(neighbors, "_MAX_BLOCK", 7 * len(reference))  # 7-row chunks, ragged end
    for got, want in zip(nearest_brute(query, reference), expected):
        np.testing.assert_array_equal(got, want)


def test_kdtree_matches_brute_force_on_mesh_vertices(small_cell):
    """Marching-cubes vertices sit on a grid, so exact ties occur: indices may
    differ there, distances may not."""
    v = small_cell.vertices
    shifted = v + 0.05
    np.testing.assert_allclose(nearest_kdtree(shifted, v)[0], nearest_brute(shifted, v)[0], rtol=1e-12, atol=0)
