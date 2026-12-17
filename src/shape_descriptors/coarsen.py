"""Equal-area coarse-graining of a triangle mesh.

The surface is cut into ``k`` patches of equal area and each patch is
replaced by one point on the surface. Point density becomes uniform per unit
area regardless of how the input was tessellated, so every frame of a time
series can be compared at the same, known resolution.

Partitioning is an area-weighted k-d tree: the elements are recursively split
along their longest axis, at the *area* median rather than the point-count
median, until each leaf holds ``A / k`` of surface area.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import Mesh, face_areas, split_components, unit_vectors


@dataclass(frozen=True)
class CoarseSurface:
    """Equal-area point sampling of a surface."""

    points: np.ndarray  # (k, 3); each lies on the input surface
    areas: np.ndarray  # (k,) surface area each point represents; sums to the mesh area
    normals: np.ndarray  # (k, 3) unit normal of each patch (area-weighted)
    component: np.ndarray  # (k,) index of the connected component (e.g. cell) each point is on

    @property
    def n_points(self) -> int:
        return len(self.points)


def coarse_grain(
    mesh: Mesh,
    n_points: int | None = None,
    *,
    area_per_point: float | None = None,
    elements_per_patch: int = 32,
) -> CoarseSurface:
    """Resample ``mesh`` to ``n_points`` points that each represent equal surface area.

    Give either ``n_points`` (fixed count per mesh) or ``area_per_point``
    (fixed density, so larger surfaces get more points).

    Each connected component (e.g. each cell of a touching pair) is
    partitioned separately, with points allotted in proportion to its area,
    so no patch spans two surfaces where they come close.

    ``elements_per_patch`` sets how finely large triangles are subdivided
    before partitioning. Patch areas can only differ by the elements that
    straddle a cut, so a higher value makes the areas more equal (default:
    ~1 % coefficient of variation).
    """
    if (n_points is None) == (area_per_point is None):
        raise ValueError("give exactly one of n_points or area_per_point")
    parts = split_components(mesh)
    part_area = np.array([face_areas(p).sum() for p in parts])
    if n_points is not None:
        k = int(n_points)
    else:
        k = max(len(parts), round(part_area.sum() / area_per_point))
    if k < len(parts):
        raise ValueError(f"need at least one point per connected component ({len(parts)})")
    allotted = _apportion(k, part_area)
    pieces = [_coarse_grain_surface(p, n, elements_per_patch) for p, n in zip(parts, allotted)]
    points, areas, normals = (np.concatenate(arrays) for arrays in zip(*pieces))
    component = np.repeat(np.arange(len(parts)), allotted)
    return CoarseSurface(points, areas, normals, component)


def _apportion(k: int, weights: np.ndarray) -> np.ndarray:
    """Split k into integers proportional to weights (largest remainder), each >= 1."""
    share = k * weights / weights.sum()
    counts = np.maximum(np.floor(share).astype(np.int64), 1)
    remainder = share - counts
    while counts.sum() < k:
        i = int(np.argmax(remainder))
        counts[i] += 1
        remainder[i] -= 1
    while counts.sum() > k:
        i = int(np.argmin(np.where(counts > 1, remainder, np.inf)))
        counts[i] -= 1
        remainder[i] += 1
    return counts


def _coarse_grain_surface(
    mesh: Mesh, k: int, elements_per_patch: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total_area = float(face_areas(mesh).sum())
    centers, areas, cross = _surface_elements(mesh, max_area=total_area / (k * elements_per_patch))
    if k > len(centers):
        raise ValueError(f"{k} points requested but the surface has only {len(centers)} elements")
    labels = _area_balanced_partition(centers, areas, k)

    patch_area = np.bincount(labels, weights=areas, minlength=k)
    patch_mean = np.stack(
        [np.bincount(labels, weights=areas * centers[:, d], minlength=k) for d in range(3)], axis=1
    ) / patch_area[:, None]
    patch_normal = np.stack(
        [np.bincount(labels, weights=cross[:, d], minlength=k) for d in range(3)], axis=1
    )

    # Represent each patch by its element closest to the patch's area-weighted
    # mean. The mean itself sits slightly inside a curved surface; an element
    # center lies exactly on the input triangles.
    gap = np.linalg.norm(centers - patch_mean[labels], axis=1)
    order = np.lexsort((gap, labels))
    first = order[np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1]]
    return centers[first], patch_area, unit_vectors(patch_normal)


def _surface_elements(mesh: Mesh, max_area: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centers, areas and cross products (2 x area x normal) of triangles, 4-way subdivided until each is <= max_area.

    Midpoint subdivision of a flat triangle leaves the surface unchanged; it
    only makes the elements fine enough to cut the surface into equal areas.
    """
    tri = mesh.vertices[mesh.faces]
    a = face_areas(mesh)
    levels = np.ceil(np.log(np.maximum(a / max_area, 1.0)) / np.log(4.0)).astype(np.int64)
    centers, areas, crosses = [], [], []
    for level in np.unique(levels):
        t = tri[levels == level]
        for _ in range(level):
            p0, p1, p2 = t[:, 0], t[:, 1], t[:, 2]
            m01, m12, m20 = (p0 + p1) / 2, (p1 + p2) / 2, (p2 + p0) / 2
            t = np.concatenate(
                [
                    np.stack(corners, axis=1)
                    for corners in ((p0, m01, m20), (m01, p1, m12), (m20, m12, p2), (m01, m12, m20))
                ]
            )
        cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        centers.append(t.mean(axis=1))
        areas.append(0.5 * np.linalg.norm(cross, axis=1))
        crosses.append(cross)
    return np.concatenate(centers), np.concatenate(areas), np.concatenate(crosses)


def _area_balanced_partition(points: np.ndarray, weights: np.ndarray, k: int) -> np.ndarray:
    """Label points into k groups of (nearly) equal total weight by recursive bisection."""
    labels = np.empty(len(points), dtype=np.int64)
    stack = [(np.arange(len(points)), k, 0)]
    while stack:
        idx, parts, offset = stack.pop()
        if parts == 1:
            labels[idx] = offset
            continue
        sub = points[idx]
        axis = np.argmax(sub.max(axis=0) - sub.min(axis=0))
        idx = idx[np.argsort(sub[:, axis], kind="stable")]
        cumulative = np.cumsum(weights[idx])
        left_parts = parts // 2
        target = cumulative[-1] * left_parts / parts
        cut = int(np.searchsorted(cumulative, target)) + 1  # left = idx[:cut]
        if cut > 1 and target - cumulative[cut - 2] < cumulative[cut - 1] - target:
            cut -= 1  # the cut one element earlier lands closer to the target
        cut = min(max(cut, left_parts), len(idx) - (parts - left_parts))
        stack.append((idx[:cut], left_parts, offset))
        stack.append((idx[cut:], parts - left_parts, offset + left_parts))
    return labels
