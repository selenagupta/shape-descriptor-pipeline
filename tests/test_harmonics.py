import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from shape_descriptors import Mesh, coarse_grain
from shape_descriptors.harmonics import (
    component,
    degree_order,
    fit_harmonics,
    outer_envelope,
    real_sph_harm,
)
from shape_descriptors.synthetic import cell_surface


def test_basis_is_orthonormal():
    x, w = np.polynomial.legendre.leggauss(20)
    azimuth = np.linspace(0, 2 * np.pi, 41)[:-1]
    polar, phi = np.meshgrid(np.arccos(x), azimuth, indexing="ij")
    weights = np.outer(w, np.full(len(azimuth), 2 * np.pi / len(azimuth))).ravel()
    y = real_sph_harm(5, polar.ravel(), phi.ravel())
    np.testing.assert_allclose((y * weights[:, None]).T @ y, np.eye(36), atol=1e-12)


def known_shape(coefficients, subdivisions=5):
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions)
    u = np.asarray(sphere.vertices)
    polar, azimuth = np.arccos(u[:, 2]), np.mod(np.arctan2(u[:, 1], u[:, 0]), 2 * np.pi)
    l_max = int(np.sqrt(len(coefficients))) - 1
    r = real_sph_harm(l_max, polar, azimuth) @ coefficients
    return Mesh(u * r[:, None], np.asarray(sphere.faces))


@pytest.fixture(scope="module")
def known():
    # Even degrees only: the shape is symmetric through the origin, so its
    # centroid stays at the origin and the coefficients are recoverable exactly.
    c = np.zeros(25)
    for lm, value in {(0, 0): 20.0, (2, 0): 3.0, (2, 2): 1.0, (4, -3): 0.5}.items():
        c[degree_order(4).index(lm)] = value
    return c, known_shape(c)


def test_recovers_known_coefficients(known):
    c, mesh = known
    fit = fit_harmonics(coarse_grain(mesh, 4000), 4, align=False)
    assert np.abs(fit.coefficients - c).max() < 0.002 * c[0]
    assert fit.non_star_fraction == 0


def test_power_spectrum_is_rotation_invariant(known):
    _, mesh = known
    rotated = Mesh(mesh.vertices @ Rotation.random(random_state=1).as_matrix().T, mesh.faces)
    a = fit_harmonics(coarse_grain(mesh, 3000), 4, align=False)
    b = fit_harmonics(coarse_grain(rotated, 3000), 4, align=False)
    np.testing.assert_allclose(a.power_spectrum(), b.power_spectrum(), rtol=0.01, atol=1e-3 * a.power_spectrum()[0])
    assert np.abs(a.coefficients - b.coefficients).max() > 0.5  # raw coefficients do change


def test_alignment_makes_coefficients_rotation_invariant():
    cell = cell_surface(1.0, voxel_size=0.4)
    rotated = Mesh(cell.vertices @ Rotation.random(random_state=2).as_matrix().T, cell.faces)
    a = fit_harmonics(coarse_grain(cell, 3000), 4)
    b = fit_harmonics(coarse_grain(rotated, 3000), 4)
    assert np.abs(a.coefficients - b.coefficients).max() < 0.01 * a.coefficients[0]


def test_coefficients_do_not_depend_on_tessellation():
    iso = cell_surface(0.5, voxel_size=0.2, z_anisotropy=1.0)
    aniso = cell_surface(0.5, voxel_size=0.3, z_anisotropy=3.0)
    a = fit_harmonics(coarse_grain(iso, 3000), 4)
    b = fit_harmonics(coarse_grain(aniso, 3000), 4)
    assert np.abs(a.coefficients - b.coefficients).max() < 0.005 * a.coefficients[0]


def test_elongation_shows_up_in_c20():
    c20 = [fit_harmonics(coarse_grain(cell_surface(t, voxel_size=0.4), 2000), 2).coefficients[6]
           for t in np.linspace(0, 1, 5)]
    assert np.all(np.diff(c20) > 0)


def test_residual_drops_with_degree(real_mesh):
    cell = component(coarse_grain(real_mesh, 4000), 0)
    residuals = [fit_harmonics(cell, l).rms_residual for l in (2, 4, 8)]
    assert residuals[0] > residuals[1] > residuals[2]


def test_outer_envelope_removes_the_shared_contact_zone(real_mesh):
    pair = coarse_grain(real_mesh, 4000)
    envelope = outer_envelope(pair, contact_distance=0.8)
    removed = 1 - envelope.areas.sum() / pair.areas.sum()
    assert 0.05 < removed < 0.3
    assert fit_harmonics(pair, 3).non_star_fraction > 0.02  # contact faces face the pair's centroid
    assert fit_harmonics(envelope, 3).non_star_fraction == 0


def test_reconstruction_matches_the_fit(real_mesh):
    cell = component(coarse_grain(real_mesh, 4000), 1)
    fit = fit_harmonics(cell, 6)
    surface = fit.to_mesh(subdivisions=3)
    local = (surface.vertices - fit.center) @ fit.rotation.T
    np.testing.assert_allclose(np.linalg.norm(local, axis=1), fit.radius(local / np.linalg.norm(local, axis=1)[:, None]))
