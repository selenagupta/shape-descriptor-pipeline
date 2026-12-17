"""Triangle-mesh container, per-vertex surface areas and file I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class Mesh:
    """Triangle surface mesh: vertex coordinates and triangle vertex indices."""

    vertices: np.ndarray  # (n, 3) float64
    faces: np.ndarray  # (f, 3) int64

    def __post_init__(self) -> None:
        object.__setattr__(self, "vertices", np.asarray(self.vertices, dtype=np.float64))
        object.__setattr__(self, "faces", np.asarray(self.faces, dtype=np.int64))
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n, 3)")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("faces must have shape (f, 3)")

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_faces(self) -> int:
        return len(self.faces)


def face_areas(mesh: Mesh) -> np.ndarray:
    """Area of each triangle."""
    a, b, c = (mesh.vertices[mesh.faces[:, i]] for i in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def vertex_areas(mesh: Mesh) -> np.ndarray:
    """Surface area represented by each vertex (one third of every incident triangle).

    These are the weights that make a sum over vertices approximate an integral
    over the surface, independent of how unevenly the mesh is tessellated.
    """
    per_corner = np.repeat(face_areas(mesh) / 3.0, 3)
    return np.bincount(mesh.faces.ravel(), weights=per_corner, minlength=mesh.n_vertices)


def vertex_normals(mesh: Mesh) -> np.ndarray:
    """Unit normal at each vertex: area-weighted average of the incident triangle normals."""
    a, b, c = (mesh.vertices[mesh.faces[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)  # length = 2 x triangle area
    summed = np.zeros_like(mesh.vertices)
    for i in range(3):
        np.add.at(summed, mesh.faces[:, i], cross)
    return unit_vectors(summed)


def unit_vectors(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norm > 0, norm, 1.0)


def surface_area(mesh: Mesh) -> float:
    return float(face_areas(mesh).sum())


def enclosed_volume(mesh: Mesh) -> float:
    """Signed volume of a closed, consistently oriented mesh (divergence theorem)."""
    a, b, c = (mesh.vertices[mesh.faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def split_components(mesh: Mesh) -> list[Mesh]:
    """Split a mesh into its connected components (e.g. one surface per cell)."""
    n = mesh.n_vertices
    f = mesh.faces
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)
    parts = []
    for c in range(n_comp):
        keep = np.flatnonzero(labels == c)
        remap = np.full(n, -1, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        comp_faces = remap[f[labels[f[:, 0]] == c]]
        parts.append(Mesh(mesh.vertices[keep], comp_faces))
    return parts


def load_mesh(path: str | Path) -> Mesh:
    """Load any mesh format trimesh reads (STL, PLY, OBJ, OFF, ...).

    Duplicate vertices are merged, which matters for STL: it stores three
    separate vertices per triangle.
    """
    import trimesh

    tm = trimesh.load(path, force="mesh", process=True)
    return Mesh(np.asarray(tm.vertices), np.asarray(tm.faces))
