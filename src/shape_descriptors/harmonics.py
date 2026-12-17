"""Spherical-harmonic shape descriptors.

A closed surface that is star-shaped about its centroid (every ray from the
centroid crosses it once) is described by its radius as a function of
direction, r(theta, phi), and that function is expanded in real spherical
harmonics:

    r(theta, phi) = sum_{l <= l_max} sum_{m=-l..l} c_lm Y_lm(theta, phi)

Degree l = 0 is the mean radius, l = 1 is ~0 once the shape is centered,
l = 2 is elongation and flattening, and higher degrees add finer detail.

The fit is a least-squares fit over the sphere of directions. Each surface
point is weighted by the solid angle its patch covers as seen from the
centroid, area * cos(normal, ray) / r**2. Equal-area points with normals
from ``coarse_grain`` give exactly these weights, so the coefficients do not
depend on how the mesh was tessellated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import sph_harm_y

from .coarsen import CoarseSurface
from .compare import surface_samples
from .mesh import Mesh


def degree_order(l_max: int) -> list[tuple[int, int]]:
    """(l, m) labels in coefficient order: (0,0), (1,-1), (1,0), (1,1), (2,-2), ..."""
    return [(l, m) for l in range(l_max + 1) for m in range(-l, l + 1)]


def real_sph_harm(l_max: int, polar: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Orthonormal real spherical harmonics, shape (n_points, (l_max + 1)**2).

    m > 0 columns go with cos(m phi), m < 0 with sin(|m| phi), so for example
    Y_1,1 ~ x, Y_1,-1 ~ y and Y_2,2 ~ x**2 - y**2.
    """
    polar, azimuth = np.asarray(polar, float), np.asarray(azimuth, float)
    columns = []
    for l, m in degree_order(l_max):
        y = sph_harm_y(l, abs(m), polar, azimuth)
        if m > 0:
            columns.append(np.sqrt(2) * (-1) ** m * y.real)
        elif m < 0:
            columns.append(np.sqrt(2) * (-1) ** m * y.imag)
        else:
            columns.append(y.real)
    return np.stack(columns, axis=1)


def _to_spherical(local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.linalg.norm(local, axis=1)
    polar = np.arccos(np.clip(local[:, 2] / np.where(r > 0, r, 1.0), -1.0, 1.0))
    azimuth = np.mod(np.arctan2(local[:, 1], local[:, 0]), 2 * np.pi)
    return r, polar, azimuth


@dataclass(frozen=True)
class HarmonicFit:
    """Radial spherical-harmonic expansion of one closed surface."""

    l_max: int
    coefficients: np.ndarray  # ((l_max + 1)**2,), ordered as degree_order(l_max)
    center: np.ndarray  # (3,) area-weighted centroid of the surface
    rotation: np.ndarray  # (3, 3); local = (p - center) @ rotation.T
    rms_residual: float  # solid-angle-weighted RMS radius error of the fit
    non_star_fraction: float  # area fraction facing the centroid (excluded from the fit)

    def power_spectrum(self) -> np.ndarray:
        """Energy per degree, sum over m of c_lm**2. Rotation-invariant, length l_max + 1."""
        return np.array([np.sum(self.coefficients[l * l : (l + 1) ** 2] ** 2) for l in range(self.l_max + 1)])

    def normalized_coefficients(self) -> np.ndarray:
        """|c_lm| / ||c||: scale-invariant share of each (l, m) term."""
        return np.abs(self.coefficients) / np.linalg.norm(self.coefficients)

    def radius(self, local_directions: np.ndarray) -> np.ndarray:
        """Fitted radius along unit directions given in the local (aligned) frame."""
        _, polar, azimuth = _to_spherical(np.asarray(local_directions, float))
        return real_sph_harm(self.l_max, polar, azimuth) @ self.coefficients

    def to_mesh(self, subdivisions: int = 4, *, local: bool = False) -> Mesh:
        """Triangulated surface of the expansion (icosphere scaled by r)."""
        import trimesh

        sphere = trimesh.creation.icosphere(subdivisions=subdivisions)
        directions = np.asarray(sphere.vertices)
        points = directions * self.radius(directions)[:, None]
        if not local:
            points = self.center + points @ self.rotation
        return Mesh(points, np.asarray(sphere.faces))


def fit_harmonics(surface: Mesh | CoarseSurface, l_max: int = 3, *, align: bool = True) -> HarmonicFit:
    """Fit r(theta, phi) of a closed surface with real spherical harmonics up to degree l_max.

    With ``align`` the surface is first rotated into its principal axes
    (longest axis = polar axis z, second = x), so that elongation shows up in
    c_2,0 and coefficients can be compared across shapes. Each axis is signed
    so that the surface's third moment along it is positive, which makes the
    frame deterministic. ``power_spectrum`` does not need alignment.
    """
    points, areas, normals = surface_samples(surface)
    center = np.average(points, axis=0, weights=areas)
    rotation = principal_axes(points - center, areas) if align else np.eye(3)
    local = (points - center) @ rotation.T
    local_normals = normals @ rotation.T

    r, polar, azimuth = _to_spherical(local)
    cos = np.einsum("ij,ij->i", local / r[:, None], local_normals)
    solid_angle = areas * np.clip(cos, 0.0, None) / r**2
    basis = real_sph_harm(l_max, polar, azimuth)
    sqrt_w = np.sqrt(solid_angle)
    coefficients, *_ = np.linalg.lstsq(basis * sqrt_w[:, None], r * sqrt_w, rcond=None)
    residual = r - basis @ coefficients
    return HarmonicFit(
        l_max=l_max,
        coefficients=coefficients,
        center=center,
        rotation=rotation,
        rms_residual=float(np.sqrt(np.average(residual**2, weights=solid_angle))),
        non_star_fraction=float(areas[cos <= 0].sum() / areas.sum()),
    )


def principal_axes(centered: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Rows: unit axes (second, third, first principal axis), right-handed, sign-fixed."""
    cov = (weights[:, None] * centered).T @ centered / weights.sum()
    _, vectors = np.linalg.eigh(cov)  # ascending eigenvalues
    axes = vectors[:, [1, 0, 2]].T  # x = middle, y = smallest, z = largest
    for i in (0, 2):
        if np.sum(weights * (centered @ axes[i]) ** 3) < 0:
            axes[i] = -axes[i]
    axes[1] = np.cross(axes[2], axes[0])
    return axes


def outer_envelope(surface: CoarseSurface, contact_distance: float) -> CoarseSurface:
    """Drop points where one component touches another, keeping the outer surface of the cluster.

    Two touching cells each have a face on their shared contact zone. Those
    faces are inside the pair, so a radial fit of the pair must ignore them.
    A point counts as contact if another component's surface is within
    ``contact_distance`` (k-d tree query against the other components).
    """
    keep = np.ones(surface.n_points, dtype=bool)
    for c in np.unique(surface.component):
        mine = surface.component == c
        if mine.all():
            break
        distance, _ = cKDTree(surface.points[~mine]).query(surface.points[mine])
        keep[np.flatnonzero(mine)[distance < contact_distance]] = False
    return CoarseSurface(
        surface.points[keep], surface.areas[keep], surface.normals[keep], surface.component[keep]
    )


def component(surface: CoarseSurface, index: int) -> CoarseSurface:
    """The points of one connected component (e.g. one cell)."""
    s = surface.component == index
    return CoarseSurface(surface.points[s], surface.areas[s], surface.normals[s], surface.component[s])
