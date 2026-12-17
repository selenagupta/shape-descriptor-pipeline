import numpy as np

from shape_descriptors.mesh import (
    enclosed_volume,
    split_components,
    surface_area,
    vertex_areas,
    vertex_normals,
)
from shape_descriptors.synthetic import cell_surface


def test_real_mesh_loads_welded_and_closed(real_mesh):
    assert (real_mesh.n_vertices, real_mesh.n_faces) == (61678, 123348)
    n_edges = len({tuple(sorted(e)) for e in real_mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)})
    # Euler characteristic V - E + F = 2 per closed genus-0 surface; this file holds two cells.
    assert real_mesh.n_vertices - n_edges + real_mesh.n_faces == 4
    assert [p.n_vertices for p in split_components(real_mesh)] == [30116, 31562]


def test_vertex_areas_sum_to_surface_area(real_mesh):
    assert np.isclose(vertex_areas(real_mesh).sum(), surface_area(real_mesh), rtol=1e-12)


def test_synthetic_sphere_matches_analytic_area_and_volume():
    sphere = cell_surface(0.0, radius=8.0, voxel_size=0.25, z_anisotropy=1.0)
    assert np.isclose(surface_area(sphere), 4 * np.pi * 8.0**2, rtol=0.01)
    assert np.isclose(enclosed_volume(sphere), 4 / 3 * np.pi * 8.0**3, rtol=0.01)


def test_normals_point_outward(small_cell):
    centered = small_cell.vertices - small_cell.vertices.mean(axis=0)
    assert (np.einsum("ij,ij->i", centered, vertex_normals(small_cell)) > 0).all()
