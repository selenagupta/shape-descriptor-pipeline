from pathlib import Path

import pytest

from shape_descriptors import load_mesh
from shape_descriptors.synthetic import cell_surface

REAL_MESH = Path(__file__).resolve().parents[1] / "data" / "pair_t1_1.stl"


@pytest.fixture(scope="session")
def real_mesh():
    """Two touching cells from a microscopy time-lapse (one time point)."""
    return load_mesh(REAL_MESH)


@pytest.fixture(scope="session")
def small_cell():
    return cell_surface(0.0, voxel_size=0.5)
