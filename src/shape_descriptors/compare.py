"""Shape distance between two surfaces from nearest-neighbor queries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coarsen import CoarseSurface
from .mesh import Mesh, vertex_areas, vertex_normals
from .neighbors import METHODS

METRICS = ("point_to_plane", "point_to_point")


@dataclass(frozen=True)
class ShapeDistance:
    chamfer: float  # symmetric mean surface distance: (mean_ab + mean_ba) / 2
    hausdorff: float  # largest distance from either surface to the other
    mean_ab: float  # area-weighted mean distance from A to B
    mean_ba: float


def surface_samples(surface: Mesh | CoarseSurface) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points, the surface area each represents, and unit normals."""
    if isinstance(surface, Mesh):
        return surface.vertices, vertex_areas(surface), vertex_normals(surface)
    return surface.points, surface.areas, surface.normals


def directed_distances(
    query: np.ndarray,
    reference: np.ndarray,
    reference_normals: np.ndarray,
    *,
    method: str = "kdtree",
    metric: str = "point_to_plane",
) -> np.ndarray:
    """Distance from each query point to the reference surface.

    ``point_to_point``: distance to the nearest reference point. It never drops
    below roughly half the reference point spacing, so it inflates as the
    reference is coarsened.
    ``point_to_plane``: distance to the tangent plane at the nearest reference
    point (as in point-to-plane ICP). It removes the in-plane component, so the
    result barely depends on sampling density.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    dist, idx = METHODS[method](query, reference)
    if metric == "point_to_point":
        return dist
    offset = query - reference[idx]
    return np.abs(np.einsum("ij,ij->i", offset, reference_normals[idx]))


def shape_distance(
    a: Mesh | CoarseSurface,
    b: Mesh | CoarseSurface,
    *,
    method: str = "kdtree",
    metric: str = "point_to_plane",
    align_centroids: bool = True,
) -> ShapeDistance:
    """Compare two surfaces by nearest-neighbor distances in both directions.

    Means are weighted by the area each point represents, so they approximate
    surface integrals and do not depend on where the mesh happens to be dense.
    With ``align_centroids`` the area-weighted centroids are superimposed
    first, which removes translation (e.g. a cell drifting between frames).
    """
    pa, wa, na = surface_samples(a)
    pb, wb, nb = surface_samples(b)
    if align_centroids:
        pa = pa - np.average(pa, axis=0, weights=wa)
        pb = pb - np.average(pb, axis=0, weights=wb)
    d_ab = directed_distances(pa, pb, nb, method=method, metric=metric)
    d_ba = directed_distances(pb, pa, na, method=method, metric=metric)
    mean_ab = float(np.average(d_ab, weights=wa))
    mean_ba = float(np.average(d_ba, weights=wb))
    return ShapeDistance(
        chamfer=0.5 * (mean_ab + mean_ba),
        hausdorff=float(max(d_ab.max(), d_ba.max())),
        mean_ab=mean_ab,
        mean_ba=mean_ba,
    )
