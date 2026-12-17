"""Shape comparison and spherical-harmonic descriptors of 3D surface meshes."""

from .coarsen import CoarseSurface, coarse_grain
from .compare import ShapeDistance, shape_distance
from .harmonics import HarmonicFit, fit_harmonics, outer_envelope
from .mesh import Mesh, load_mesh
from .neighbors import nearest_brute, nearest_kdtree

__all__ = [
    "CoarseSurface",
    "HarmonicFit",
    "Mesh",
    "ShapeDistance",
    "coarse_grain",
    "fit_harmonics",
    "load_mesh",
    "nearest_brute",
    "nearest_kdtree",
    "outer_envelope",
    "shape_distance",
]
