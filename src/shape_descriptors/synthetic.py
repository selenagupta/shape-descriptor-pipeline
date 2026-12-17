"""Synthetic cell-like surfaces for tests and benchmarks.

``cell_surface`` builds a mesh the way a segmentation pipeline does: an
implicit 3D shape is voxelized and meshed with marching cubes. Anisotropic
voxels (coarser in z, as in confocal stacks) give the uneven triangle density
real meshes have.
"""

from __future__ import annotations

import numpy as np
from skimage.measure import marching_cubes

from .mesh import Mesh

_BUMP_DIRECTION = np.array([1.0, 1.0, 0.5]) / np.linalg.norm([1.0, 1.0, 0.5])


def cell_radius(directions: np.ndarray, t: float, radius: float) -> np.ndarray:
    """Radius of the shape along unit ``directions`` at time ``t`` in [0, 1].

    Over time the cell elongates along x (volume-preserving ellipsoid) and grows
    a protrusion along a fixed direction.
    """
    stretch = 1.0 + 0.25 * t
    axes = radius * np.array([stretch, stretch**-0.5, stretch**-0.5])
    ellipsoid = 1.0 / np.sqrt(((directions / axes) ** 2).sum(axis=-1))
    angle = np.arccos(np.clip(directions @ _BUMP_DIRECTION, -1.0, 1.0))
    return ellipsoid * (1.0 + 0.3 * t * np.exp(-(angle**2) / (2 * 0.35**2)))


def cell_surface(
    t: float = 0.0,
    *,
    radius: float = 8.0,
    voxel_size: float = 0.25,
    z_anisotropy: float = 2.0,
) -> Mesh:
    """Marching-cubes mesh of the synthetic cell at time ``t``.

    The cell also drifts with ``t``; centroid alignment in
    :func:`shape_descriptors.compare.shape_distance` removes that.
    """
    spacing = np.array([voxel_size, voxel_size, voxel_size * z_anisotropy])
    center = radius * np.array([0.2, -0.1, 0.05]) * t
    half = 1.6 * radius
    axes = [np.arange(-half, half + s, s) for s in spacing]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1) - center
    r = np.linalg.norm(grid, axis=-1)
    directions = grid / np.where(r > 0, r, 1.0)[..., None]
    inside = cell_radius(directions, t, radius) - r  # > 0 inside the cell
    verts, faces, _, _ = marching_cubes(inside, level=0.0, spacing=tuple(spacing))
    origin = np.array([a[0] for a in axes]) + center
    return Mesh(verts + origin, faces[:, ::-1])  # outward-facing normals


def smooth_deformation(mesh: Mesh, amplitude: float, *, seed: int = 0) -> Mesh:
    """Displace vertices by a smooth random field (stand-in for the next frame of a real mesh).

    The field is a sum of a few long-wavelength sinusoids, so nearby vertices
    move together and the surface stays intact. ``amplitude`` is the largest
    displacement per axis.
    """
    rng = np.random.default_rng(seed)
    v = mesh.vertices
    extent = np.ptp(v, axis=0).max()
    out = v.copy()
    for d in range(3):
        for _ in range(3):
            k = rng.normal(size=3)
            k *= 2 * np.pi / (extent * rng.uniform(0.8, 1.6)) / np.linalg.norm(k)
            out[:, d] += amplitude / 3 * np.sin(v @ k + rng.uniform(0, 2 * np.pi))
    return Mesh(out, mesh.faces)
