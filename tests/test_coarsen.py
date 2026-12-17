import numpy as np
import pytest
import trimesh

from shape_descriptors import coarse_grain
from shape_descriptors.coarsen import _apportion
from shape_descriptors.mesh import split_components, surface_area, vertex_areas
from shape_descriptors.synthetic import cell_surface


@pytest.fixture(scope="module")
def coarse_real(real_mesh):
    return coarse_grain(real_mesh, 2000)


def test_patches_have_equal_area(real_mesh, coarse_real):
    areas = coarse_real.areas
    assert coarse_real.n_points == 2000
    assert np.isclose(areas.sum(), surface_area(real_mesh), rtol=1e-12)
    # Real mesh: per-vertex areas vary 39-fold; patch areas vary ~1 %.
    assert areas.std() / areas.mean() < 0.02
    assert np.abs(areas / areas.mean() - 1).max() < 0.07


def test_points_lie_on_input_surface(real_mesh, coarse_real):
    tm = trimesh.Trimesh(real_mesh.vertices, real_mesh.faces, process=False)
    _, dist, _ = trimesh.proximity.closest_point(tm, coarse_real.points)
    assert dist.max() < 1e-9


def test_each_cell_gets_points_in_proportion_to_its_area(real_mesh, coarse_real):
    parts = split_components(real_mesh)
    expected = _apportion(2000, np.array([surface_area(p) for p in parts]))
    owner = np.argmin(
        [trimesh.proximity.closest_point(trimesh.Trimesh(p.vertices, p.faces), coarse_real.points)[1] for p in parts],
        axis=0,
    )
    np.testing.assert_array_equal(np.bincount(owner), expected)


def test_area_per_point_fixes_density():
    small, large = cell_surface(0.0, radius=6.0, voxel_size=0.4), cell_surface(0.0, radius=9.0, voxel_size=0.4)
    a, b = coarse_grain(small, area_per_point=0.5), coarse_grain(large, area_per_point=0.5)
    assert a.n_points == round(surface_area(small) / 0.5)
    assert np.isclose(a.areas.mean(), b.areas.mean(), rtol=0.01)


def test_result_does_not_depend_on_tessellation():
    """Same shape meshed with isotropic vs 3x anisotropic voxels: raw vertex sets
    weight the surface differently, equal-area points do not."""
    fine = cell_surface(0.5, voxel_size=0.2, z_anisotropy=1.0)
    aniso = cell_surface(0.5, voxel_size=0.3, z_anisotropy=3.0)

    def second_moment(points, weights):
        c = points - np.average(points, axis=0, weights=weights)
        return np.einsum("i,ij,ik->jk", weights, c, c) / weights.sum()

    raw_gap = np.abs(second_moment(fine.vertices, np.ones(fine.n_vertices))
                     - second_moment(aniso.vertices, np.ones(aniso.n_vertices))).max()
    cf, ca = coarse_grain(fine, 2000), coarse_grain(aniso, 2000)
    coarse_gap = np.abs(second_moment(cf.points, cf.areas) - second_moment(ca.points, ca.areas)).max()
    reference = second_moment(fine.vertices, vertex_areas(fine))
    assert coarse_gap < 0.005 * np.abs(reference).max() < raw_gap


def test_normals_point_outward(small_cell):
    coarse = coarse_grain(small_cell, 300)
    centered = coarse.points - small_cell.vertices.mean(axis=0)
    assert (np.einsum("ij,ij->i", centered, coarse.normals) > 0).all()
    np.testing.assert_allclose(np.linalg.norm(coarse.normals, axis=1), 1.0)


def test_apportion_sums_and_respects_minimum():
    counts = _apportion(10, np.array([1.0, 1.0, 100.0]))
    assert counts.sum() == 10 and counts.min() >= 1


def test_rejects_ambiguous_density(small_cell):
    with pytest.raises(ValueError):
        coarse_grain(small_cell, 100, area_per_point=1.0)
    with pytest.raises(ValueError):
        coarse_grain(small_cell)
