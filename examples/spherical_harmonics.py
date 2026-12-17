"""Spherical-harmonic descriptors of the real two-cell mesh.

Run:  poetry run python examples/spherical_harmonics.py
Writes docs/sh_reconstruction.png, docs/sh_coefficients.png and
benchmarks/results/sh_*.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

from shape_descriptors import coarse_grain, load_mesh
from shape_descriptors.harmonics import component, degree_order, fit_harmonics, outer_envelope

ROOT = Path(__file__).resolve().parents[1]
CONTACT_DISTANCE = 0.8  # smallest value at which the pair's envelope is star-shaped
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def surface_panel(ax, vertices, faces, color, title):
    ax.plot_trisurf(*vertices.T, triangles=faces, color=color, linewidth=0, antialiased=False,
                    shade=True, lightsource=LightSource(azdeg=315, altdeg=35))
    ax.set_title(title, color=INK, fontsize=10)
    ax.set_proj_type("ortho")
    ax.view_init(elev=20, azim=-60)
    ax.set_axis_off()


def main():
    mesh = load_mesh(ROOT / "data" / "pair_t1_1.stl")
    pair = coarse_grain(mesh, 8000)
    envelope = outer_envelope(pair, CONTACT_DISTANCE)
    fits = {l: fit_harmonics(envelope, l) for l in range(13)}
    frame = fits[2]  # the aligned frame (center, rotation) is the same for every degree
    cells = [component(pair, k) for k in (0, 1)]
    cell_fits = [{l: fit_harmonics(c, l) for l in range(13)} for c in cells]

    # Reconstructions, all drawn in the pair's principal frame, long axis horizontal.
    def display(points):
        local = (points - frame.center) @ frame.rotation.T
        return local[:, [2, 0, 1]]

    fig = plt.figure(figsize=(10, 2.6), dpi=200)
    panels = [(display(mesh.vertices), mesh.faces, "#bdbdbd", f"input: {mesh.n_vertices:,} vertices")]
    for l in (2, 4, 10):
        recon = fits[l].to_mesh(subdivisions=5)
        panels.append((display(recon.vertices), recon.faces, BLUE, f"l ≤ {l}: {(l + 1) ** 2} coefficients"))
    lo = np.min([v.min(axis=0) for v, *_ in panels], axis=0)
    hi = np.max([v.max(axis=0) for v, *_ in panels], axis=0)
    for i, (v, f, color, title) in enumerate(panels):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        surface_panel(ax, v, f, color, title)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
        ax.set_box_aspect(hi - lo, zoom=1.1)
    fig.subplots_adjust(left=0, right=1, top=0.88, bottom=0, wspace=0)
    fig.savefig(ROOT / "docs" / "sh_reconstruction.png")

    # Coefficient shares (l <= 3) and fit residual vs degree.
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), dpi=200, gridspec_kw={"width_ratios": [1.6, 1]})
    labels = degree_order(3)
    share = fits[3].normalized_coefficients()
    x = np.arange(len(labels))
    left.vlines(x, 0, share, color=BLUE, lw=2)
    left.plot(x, share, "o", color=BLUE, ms=6, mec="white", mew=1.5)
    left.set_xticks(x, [f"({l},{m})" for l, m in labels], rotation=45, fontsize=7)
    left.set_ylabel("|c_lm| / ||c||", color=MUTED)
    left.set_title("coefficient share, pair envelope (l ≤ 3)", color=INK, fontsize=10)
    degrees = np.arange(13)
    for name, color, series in [("pair", BLUE, fits), ("cell 0", ORANGE, cell_fits[0]), ("cell 1", AQUA, cell_fits[1])]:
        rms = [series[l].rms_residual for l in degrees]
        right.plot(degrees, rms, color=color, lw=2, marker="o", ms=4, mec="white", mew=1)
        right.annotate(name, (degrees[-1], rms[-1]), xytext=(6, 0), textcoords="offset points",
                       va="center", color=INK, fontsize=8)
    right.set_yscale("log")
    right.set_xlim(-0.5, 14.5)
    right.set_xlabel("l_max", color=MUTED)
    right.set_ylabel("RMS radius error (mesh units)", color=MUTED)
    right.set_title("fit error vs degree", color=INK, fontsize=10)
    for ax in (left, right):
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bdbdbd")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "sh_coefficients.png")

    out = ROOT / "benchmarks" / "results"
    with open(out / "sh_pair_coefficients.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["l", "m", "coefficient", "share"])
        for (l, m), c, s in zip(labels, fits[3].coefficients, share):
            w.writerow([l, m, f"{c:.6g}", f"{s:.6g}"])
    with open(out / "sh_fit_error.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["l_max", "n_coefficients", "rms_pair", "rms_cell0", "rms_cell1"])
        for l in degrees:
            w.writerow([l, (l + 1) ** 2, f"{fits[l].rms_residual:.4g}",
                        f"{cell_fits[0][l].rms_residual:.4g}", f"{cell_fits[1][l].rms_residual:.4g}"])

    removed = 1 - envelope.areas.sum() / pair.areas.sum()
    print(f"contact zone removed: {100 * removed:.1f} % of surface area")
    print(f"mean radius c00/sqrt(4 pi): {fits[3].coefficients[0] / np.sqrt(4 * np.pi):.3f}")
    print("shares > 0.03:", [(lm, round(s, 3)) for lm, s in zip(labels, share) if s > 0.03])
    print("power spectrum (l <= 3):", np.round(fits[3].power_spectrum(), 2))
    for l in (2, 4, 6, 10):
        print(f"l_max {l:2d}: rms pair {fits[l].rms_residual:.3f}, cells "
              f"{cell_fits[0][l].rms_residual:.3f} / {cell_fits[1][l].rms_residual:.3f}")


if __name__ == "__main__":
    main()
