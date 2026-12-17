"""Command line: compare two surface meshes, e.g. one cell at consecutive time points."""

from __future__ import annotations

import argparse
import time

from .coarsen import coarse_grain
from .compare import METRICS, shape_distance
from .mesh import load_mesh
from .neighbors import METHODS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_a", help="mesh file (STL, PLY, OBJ, ...)")
    parser.add_argument("mesh_b")
    density = parser.add_mutually_exclusive_group()
    density.add_argument("--points", type=int, help="coarse-grain each mesh to this many equal-area points")
    density.add_argument("--area-per-point", type=float, help="coarse-grain to this surface area per point")
    parser.add_argument("--method", choices=sorted(METHODS), default="kdtree")
    parser.add_argument("--metric", choices=METRICS, default=METRICS[0])
    parser.add_argument("--no-align", action="store_true", help="skip centroid alignment")
    parser.add_argument("--save-mat", metavar="PATH", help="save the coarse points, areas and normals for MATLAB")
    args = parser.parse_args(argv)

    a, b = load_mesh(args.mesh_a), load_mesh(args.mesh_b)
    print(f"A: {a.n_vertices} vertices, {a.n_faces} triangles")
    print(f"B: {b.n_vertices} vertices, {b.n_faces} triangles")

    if args.points or args.area_per_point:
        start = time.perf_counter()
        a = coarse_grain(a, args.points, area_per_point=args.area_per_point)
        b = coarse_grain(b, args.points, area_per_point=args.area_per_point)
        print(f"coarse-grained to {a.n_points} / {b.n_points} points in {time.perf_counter() - start:.2f} s")
        if args.save_mat:
            from scipy.io import savemat

            fields = ("points", "areas", "normals")
            savemat(
                args.save_mat,
                {
                    f"{name}_{field}": getattr(surface, field).reshape(surface.n_points, -1)
                    for name, surface in (("a", a), ("b", b))
                    for field in fields
                },
            )
            print(f"saved {args.save_mat}")
    elif args.save_mat:
        parser.error("--save-mat needs --points or --area-per-point")

    start = time.perf_counter()
    d = shape_distance(a, b, method=args.method, metric=args.metric, align_centroids=not args.no_align)
    print(f"compared ({args.method}, {args.metric}) in {time.perf_counter() - start:.3f} s")
    print(f"chamfer (mean surface distance): {d.chamfer:.4f}")
    print(f"hausdorff (max surface distance): {d.hausdorff:.4f}")


if __name__ == "__main__":
    main()
