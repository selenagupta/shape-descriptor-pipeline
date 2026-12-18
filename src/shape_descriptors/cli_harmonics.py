"""Command line: spherical-harmonic shape descriptors of a surface mesh."""

from __future__ import annotations

import argparse

import numpy as np

from .coarsen import coarse_grain
from .harmonics import component, degree_order, fit_harmonics, outer_envelope
from .mesh import load_mesh


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", help="mesh file (STL, PLY, OBJ, ...)")
    parser.add_argument("--l-max", type=int, default=3, help="highest degree (default 3)")
    parser.add_argument("--points", type=int, default=8000, help="equal-area points to fit (default 8000)")
    parser.add_argument("--per-cell", action="store_true", help="fit each connected component separately")
    parser.add_argument("--contact-distance", type=float,
                        help="for several touching components: drop points this close to another one "
                             "and fit the outer envelope")
    parser.add_argument("--save-mat", metavar="PATH", help="save coefficients for MATLAB")
    parser.add_argument("--meshes", metavar="DIR",
                        help="write the input and its expansions as PLY meshes, in the shape's principal-axis "
                             "frame, colored by signed distance to the input (for blender/render_harmonics.py)")
    parser.add_argument("--mesh-degrees", type=int, nargs="+", metavar="L",
                        help="with --meshes: the degrees to write (default: 2, 4 and --l-max)")
    args = parser.parse_args(argv)

    surface = coarse_grain(load_mesh(args.mesh), args.points)
    n_parts = int(surface.component.max()) + 1
    if args.per_cell:
        targets = {f"cell{k}": component(surface, k) for k in range(n_parts)}
    else:
        if n_parts > 1 and args.contact_distance is None:
            parser.error(f"mesh has {n_parts} components: pass --contact-distance or --per-cell")
        targets = {"surface": outer_envelope(surface, args.contact_distance) if n_parts > 1 else surface}

    labels = degree_order(args.l_max)
    results = {}
    for name, target in targets.items():
        fit = fit_harmonics(target, args.l_max)
        results[name] = fit
        print(f"{name}: RMS radius error {fit.rms_residual:.4f}, non-star area {100 * fit.non_star_fraction:.2f} %")
        for (l, m), c, share in zip(labels, fit.coefficients, fit.normalized_coefficients()):
            print(f"  c({l},{m:+d}) = {c:10.4f}   share {share:.3f}")
        print("  power per degree:", np.array2string(fit.power_spectrum(), precision=3))

    if args.meshes:
        from .render_meshes import write_meshes

        degrees = sorted(set(args.mesh_degrees or [d for d in (2, 4) if d < args.l_max] + [args.l_max]))
        mesh = load_mesh(args.mesh)
        for name, target in targets.items():
            info = write_meshes(mesh, target, degrees, args.meshes, name)
            print(f"wrote {len(degrees) + 1} meshes for {name} to {args.meshes} "
                  f"(colors: ±{info['color_range']} distance)")

    if args.save_mat:
        from scipy.io import savemat

        data = {"lm": np.array(labels)}
        for name, fit in results.items():
            data[f"{name}_coefficients"] = fit.coefficients.reshape(-1, 1)
            data[f"{name}_power"] = fit.power_spectrum().reshape(-1, 1)
            data[f"{name}_center"] = fit.center.reshape(1, 3)
            data[f"{name}_rotation"] = fit.rotation
        savemat(args.save_mat, data)
        print(f"saved {args.save_mat}")


if __name__ == "__main__":
    main()
