"""Render a surface and its spherical-harmonic expansions side by side in Blender.

The input (each connected component, e.g. each cell, in its own color) and
each expansion, colored by its signed distance to the input: red where the
expansion lies outside the input surface, blue where it lies inside, white
where they meet. All shapes are in the same principal-axis frame (long axis
up) and at the same scale, with a label under each and a color bar.

Runs inside Blender or with the `bpy` module (pip install bpy); the meshes come
from shape-harmonics, which needs the rest of this package:

    poetry run shape-harmonics data/pair_t1_1.stl --contact-distance 0.8 --l-max 10 --meshes out/sh
    python blender/render_harmonics.py out/sh/surface_meshes.json -o docs/sh_blender.png

Inside Blender use `blender -b -P blender/render_harmonics.py -- <args>`. Add
--blend to also save the scene.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

L_LE = "l \u2264 "  # "l <= "


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meshes", type=Path, help="<name>_meshes.json written by shape-harmonics --meshes")
    ap.add_argument("-o", "--out", type=Path, default=Path("sh_blender.png"))
    ap.add_argument("--size", type=int, nargs=2, default=[1800, 900], metavar=("W", "H"))
    ap.add_argument("--samples", type=int, default=48, help="Cycles samples")
    ap.add_argument("--view", type=float, nargs=2, default=[12.0, -35.0], metavar=("ELEV", "AZIM"),
                    help="turn of every shape about its long axis (AZIM) and camera elevation (ELEV), degrees")
    ap.add_argument("--blend", type=Path, help="also save the scene as this .blend file")
    return ap.parse_args(argv)


def vertex_color_material(name):
    """Principled BSDF whose base color is the mesh's vertex colors."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    attr = nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "Col"
    links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.5
    return mat


def ink_material(name, rgba):
    """Unlit color, for text: exactly `rgba` whatever the lighting."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.remove(nodes["Principled BSDF"])
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = rgba
    mat.node_tree.links.new(emit.outputs["Emission"], nodes["Material Output"].inputs["Surface"])
    return mat


def import_ply(path):
    before = set(bpy.context.scene.objects)
    bpy.ops.wm.ply_import(filepath=str(path), import_colors="SRGB")
    (obj,) = set(bpy.context.scene.objects) - before
    obj.data.color_attributes.active_color = obj.data.color_attributes[0]
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def text(body, location, size, material):
    curve = bpy.data.curves.new(f"text_{body}", "FONT")
    curve.body = body
    curve.size = size
    curve.align_x = "CENTER"
    obj = bpy.data.objects.new(f"text_{body}", curve)
    obj.location = location
    obj.rotation_euler = (math.radians(90), 0, 0)  # face the camera (looking along +y)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def color_bar(limit, center, width, height, ink):
    """A strip from blue (-limit) through white to red (+limit), built from the same color map."""
    n = 64
    blue, white, red = (0.17, 0.37, 0.75), (0.96, 0.96, 0.96), (0.80, 0.20, 0.15)
    mesh = bpy.data.meshes.new("color_bar")
    verts, faces, cols = [], [], []
    for i in range(n + 1):
        x = center.x - width / 2 + width * i / n
        verts += [(x, center.y, center.z - height / 2), (x, center.y, center.z + height / 2)]
    for i in range(n):
        faces.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
    mesh.from_pydata(verts, [], faces)
    attr = mesh.color_attributes.new("Col", "BYTE_COLOR", "POINT")
    for i in range(n + 1):
        t = 2 * i / n - 1
        a, b = (white, blue) if t < 0 else (white, red)
        rgb = tuple(a[k] + (b[k] - a[k]) * abs(t) for k in range(3))
        for v in (2 * i, 2 * i + 1):
            attr.data[v].color_srgb = (*rgb, 1.0)
    obj = bpy.data.objects.new("color_bar", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mat = vertex_color_material("color_bar")
    mat.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 0.0
    obj.data.materials.append(mat)
    size = height * 1.6
    below = center.z - height / 2 - 1.3 * size
    for value, x in ((-limit, center.x - width / 2), (0.0, center.x), (limit, center.x + width / 2)):
        text(f"{value:+.1f}" if value else "0", (x, center.y, below), size, ink)
    text("distance to the input surface (+ outside)", (center.x, center.y, below - 1.4 * size), size, ink)


def main():
    p = parse_args()
    info = json.loads(p.meshes.read_text())
    folder = p.meshes.parent
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    names = ["input"] + [f"l{d}" for d in info["degrees"]]
    labels = ["input"] + [f"{L_LE}{d}" for d in info["degrees"]]
    objs = [import_ply(folder / info["files"][n]) for n in names]
    mat = vertex_color_material("vertex_colors")
    turn = math.radians(p.view[1])
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(mat)
        o.rotation_euler = (0, 0, turn)  # about the long axis (z)
    bpy.context.view_layer.update()

    # Side by side along x, same scale, centers at the same height.
    widths = [max((o.matrix_world @ Vector(c)).x for c in o.bound_box) -
              min((o.matrix_world @ Vector(c)).x for c in o.bound_box) for o in objs]
    heights = [o.dimensions.z for o in objs]
    gap = 0.25 * max(widths)
    x = 0.0
    for o, w in zip(objs, widths):
        o.location = (x + w / 2, 0, 0)
        x += w + gap
    total = x - gap
    for o in objs:
        o.location.x -= total / 2
    bpy.context.view_layer.update()

    ink = ink_material("ink", (0.08, 0.08, 0.08, 1.0))
    tall = max(heights)
    label_size = 0.09 * tall
    front = -max(o.dimensions.y for o in objs)  # labels in front of the shapes
    for o, label in zip(objs, labels):
        text(label, (o.location.x, front, -tall / 2 - 1.6 * label_size), label_size, ink)
    color_bar(info["color_range"], Vector((total / 2 - 1.1 * widths[-1], front, -tall / 2 - 4.4 * label_size)),
              2.0 * widths[-1], 0.4 * label_size, ink)

    # World, light, camera: orthographic, looking along +y, tilted down by ELEV.
    # White behind the shapes, but a dimmer sky lighting them, so white surfaces still show their shading.
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    sky = nodes["Background"]
    sky.inputs["Color"].default_value = (1, 1, 1, 1)
    sky.inputs["Strength"].default_value = 0.35
    backdrop = nodes.new("ShaderNodeBackground")
    backdrop.inputs["Color"].default_value = (1, 1, 1, 1)
    mix = nodes.new("ShaderNodeMixShader")
    camera_ray = nodes.new("ShaderNodeLightPath")
    links.new(camera_ray.outputs["Is Camera Ray"], mix.inputs["Fac"])
    links.new(sky.outputs["Background"], mix.inputs[1])
    links.new(backdrop.outputs["Background"], mix.inputs[2])
    links.new(mix.outputs["Shader"], nodes["World Output"].inputs["Surface"])
    scene.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(-30))
    scene.collection.objects.link(sun)
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    cam.data.type = "ORTHO"
    elev = math.radians(p.view[0])
    distance = 10 * tall
    bottom = -tall / 2 - 7.5 * label_size
    mid_z = (tall / 2 + bottom) / 2
    cam.location = (0, -distance * math.cos(elev), mid_z + distance * math.sin(elev))
    cam.rotation_euler = (math.radians(90) - elev, 0, 0)
    w, h = p.size
    cam.data.ortho_scale = max(1.08 * total, 1.08 * (tall / 2 - bottom) * w / h)
    scene.collection.objects.link(cam)
    scene.camera = cam

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = p.samples
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"  # vertex colors as written
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(p.out.resolve())
    bpy.ops.render.render(write_still=True)
    if p.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(p.blend.resolve()))
    print(f"-> {p.out}")


if __name__ == "__main__":
    main()
