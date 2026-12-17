import numpy as np
import pytest
from scipy.stats import spearmanr

from shape_descriptors import Mesh, coarse_grain, shape_distance
from shape_descriptors.synthetic import cell_surface, smooth_deformation


def test_identical_surfaces_have_zero_distance(small_cell):
    d = shape_distance(small_cell, small_cell)
    assert d.chamfer == 0 and d.hausdorff == 0


def test_centroid_alignment_removes_translation(small_cell):
    moved = Mesh(small_cell.vertices + [3.0, -1.0, 2.0], small_cell.faces)
    assert shape_distance(small_cell, moved).chamfer < 1e-12
    assert shape_distance(small_cell, moved, align_centroids=False).chamfer > 1.0


@pytest.mark.parametrize("metric", ["point_to_plane", "point_to_point"])
def test_kdtree_and_brute_force_give_identical_results(small_cell, metric):
    other = cell_surface(0.6, voxel_size=0.5)
    tree = shape_distance(small_cell, other, method="kdtree", metric=metric)
    brute = shape_distance(small_cell, other, method="brute", metric=metric)
    for field in ("chamfer", "hausdorff", "mean_ab", "mean_ba"):
        assert getattr(tree, field) == pytest.approx(getattr(brute, field), rel=1e-12)


@pytest.fixture(scope="module")
def real_pair(real_mesh):
    return real_mesh, smooth_deformation(real_mesh, amplitude=0.5)


def test_coarse_graining_keeps_real_mesh_distance(real_pair):
    a, b = real_pair
    full = shape_distance(a, b).chamfer
    coarse = shape_distance(coarse_grain(a, 4000), coarse_grain(b, 4000)).chamfer
    assert coarse == pytest.approx(full, rel=0.03)


def test_point_to_point_distance_inflates_when_coarse(real_pair):
    """Why point-to-plane is the default: point-to-point has a floor of about half the point spacing."""
    a, b = real_pair
    full = shape_distance(a, b, metric="point_to_point").chamfer
    coarse = shape_distance(coarse_grain(a, 4000), coarse_grain(b, 4000), metric="point_to_point").chamfer
    assert coarse > 1.3 * full


def test_time_series_ranking_is_preserved():
    frames = [cell_surface(t, voxel_size=0.3) for t in np.linspace(0, 1, 6)]
    coarse = [coarse_grain(f, 1500) for f in frames]
    pairs = [(i, j) for i in range(len(frames)) for j in range(i + 1, len(frames))]
    full_d = np.array([shape_distance(frames[i], frames[j]).chamfer for i, j in pairs])
    coarse_d = np.array([shape_distance(coarse[i], coarse[j]).chamfer for i, j in pairs])
    assert np.abs(coarse_d / full_d - 1).max() < 0.05
    assert spearmanr(full_d, coarse_d).statistic > 0.99
