"""Meshes for rendering: a surface and its spherical-harmonic expansions, colored by distance to it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .coarsen import CoarseSurface
from .harmonics import fit_harmonics
from .mesh import Mesh, split_components
from .neighbors import nearest_kdtree

BLUE, WHITE, RED = np.array([0.17, 0.37, 0.75]), np.array([0.96, 0.96, 0.96]), np.array([0.80, 0.20, 0.15])
CELL_COLORS = np.array([[0.78, 0.78, 0.76], [0.55, 0.56, 0.58], [0.68, 0.66, 0.62], [0.45, 0.46, 0.48]])  # grays


def signed_distance(points: np.ndarray, surface: CoarseSurface) -> np.ndarray:
    """Point-to-plane distance from each point to the surface, positive outside (along the surface normals)."""
    _, idx = nearest_kdtree(points, surface.points)
    return np.einsum("ij,ij->i", points - surface.points[idx], surface.normals[idx])


def diverging(values: np.ndarray, limit: float) -> np.ndarray:
    """RGBA (uint8): blue below 0, white at 0, red above, saturated at ±limit."""
    t = np.clip(values / limit, -1, 1)[:, None]
    rgb = np.where(t < 0, WHITE + (BLUE - WHITE) * -t, WHITE + (RED - WHITE) * t)
    return np.hstack([np.round(rgb * 255), np.full((len(t), 1), 255)]).astype(np.uint8)


def write_meshes(mesh: Mesh, surface: CoarseSurface, degrees: list[int], out: str | Path,
                 name: str = "surface", subdivisions: int = 5) -> dict:
    """Write `<name>_input.ply` and `<name>_l<L>.ply` per degree, plus `<name>_meshes.json`.

    All meshes are in the principal-axis frame of the fit (long axis = z), so
    they can be set side by side. Each expansion is colored by its signed
    distance to the input surface (`surface`: the points it was fitted to);
    the input is colored by connected component. The JSON lists the files,
    the color range and each fit's RMS radius error.
    """
    import trimesh

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fits = {d: fit_harmonics(surface, d) for d in degrees}
    frame = fits[degrees[-1]]  # every fit of the same surface has the same center and axes
    to_local = lambda p: (p - frame.center) @ frame.rotation.T  # noqa: E731
    local_surface = CoarseSurface(to_local(surface.points), surface.areas, surface.normals @ frame.rotation.T,
                                  surface.component)
    expansions = {d: f.to_mesh(subdivisions, local=True) for d, f in fits.items()}
    distances = {d: signed_distance(m.vertices, local_surface) for d, m in expansions.items()}
    limit = float(np.ceil(10 * np.percentile(np.abs(np.concatenate(list(distances.values()))), 95)) / 10)

    parts, colors = [], []
    for k, part in enumerate(split_components(mesh)):
        parts.append(part)
        colors.append(np.tile(np.r_[np.round(CELL_COLORS[k % len(CELL_COLORS)] * 255), 255], (part.n_vertices, 1)))
    offsets = np.cumsum([0] + [p.n_vertices for p in parts[:-1]])
    vertices = to_local(np.vstack([p.vertices for p in parts]))
    faces = np.vstack([p.faces + o for p, o in zip(parts, offsets)])
    files = {"input": f"{name}_input.ply"}
    trimesh.Trimesh(vertices, faces, vertex_colors=np.vstack(colors).astype(np.uint8), process=False).export(
        out / files["input"])
    for d, m in expansions.items():
        files[f"l{d}"] = f"{name}_l{d}.ply"
        trimesh.Trimesh(m.vertices, m.faces, vertex_colors=diverging(distances[d], limit), process=False).export(
            out / files[f"l{d}"])
    info = dict(files=files, degrees=degrees, color_range=limit,
                rms_radius_error={str(d): fits[d].rms_residual for d in degrees},
                mean_abs_distance={str(d): float(np.mean(np.abs(distances[d]))) for d in degrees})
    (out / f"{name}_meshes.json").write_text(json.dumps(info, indent=2))
    return info
