import json

import numpy as np
import trimesh

from shape_descriptors import Mesh, coarse_grain
from shape_descriptors.harmonics import outer_envelope
from shape_descriptors.render_meshes import diverging, signed_distance, write_meshes


def sphere(radius, center=(0.0, 0.0, 0.0)):
    s = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    return Mesh(np.asarray(s.vertices) + center, np.asarray(s.faces))


def test_signed_distance_is_positive_outside():
    surface = coarse_grain(sphere(5.0), 2000)
    np.testing.assert_allclose(signed_distance(sphere(5.5).vertices, surface), 0.5, atol=0.02)
    np.testing.assert_allclose(signed_distance(sphere(4.0).vertices, surface), -1.0, atol=0.02)


def test_color_map_ends_and_middle():
    rgba = diverging(np.array([-2.0, -1.0, 0.0, 1.0, 3.0]), 1.0)
    assert rgba.dtype == np.uint8 and rgba.shape == (5, 4)
    assert (rgba[0] == rgba[1]).all() and (rgba[3] == rgba[4]).all()  # saturated beyond ±limit
    assert rgba[1, 2] > rgba[1, 0] and rgba[3, 0] > rgba[3, 2]  # blue inside, red outside
    assert (rgba[2, :3] > 240).all()  # white at zero


def test_writes_input_and_expansions(tmp_path, real_mesh):
    pair = outer_envelope(coarse_grain(real_mesh, 4000), 0.8)
    info = write_meshes(real_mesh, pair, [2, 6], tmp_path, "pair", subdivisions=3)
    assert json.loads((tmp_path / "pair_meshes.json").read_text()) == info
    assert set(info["files"]) == {"input", "l2", "l6"}
    assert info["mean_abs_distance"]["6"] < info["mean_abs_distance"]["2"]
    for name in info["files"].values():
        m = trimesh.load(tmp_path / name, process=False)
        assert len(m.visual.vertex_colors) == len(m.vertices)
    inp = trimesh.load(tmp_path / info["files"]["input"], process=False)
    assert len(inp.vertices) == real_mesh.n_vertices
    # In the principal-axis frame: centered, longest along z.
    extent = np.ptp(np.asarray(inp.vertices), axis=0)
    assert extent.argmax() == 2 and np.abs(np.asarray(inp.vertices).mean(0)).max() < 0.1 * extent.max()
