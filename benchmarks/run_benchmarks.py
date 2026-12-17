"""Benchmarks for the README.

1. Nearest-neighbor scaling: brute force vs k-d tree on synthetic meshes, 1k-64k vertices.
2. Real mesh (data/pair_t1_1.stl, 61,678 vertices) vs a smoothly deformed copy:
   runtime and accuracy of each pipeline variant against the exact surface distance.
3. Synthetic time series: all-pairs comparison of frames at full vs coarse resolution.

Run:  poetry run python benchmarks/run_benchmarks.py
Writes benchmarks/results/ (CSV, machine.json, summary.md) and docs/nn_scaling.png.
Everything runs single-threaded (k-d tree workers=1; cdist does not use BLAS threads).
"""

from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import trimesh
from scipy.stats import spearmanr

from shape_descriptors import coarse_grain, load_mesh, nearest_brute, nearest_kdtree, shape_distance
from shape_descriptors.mesh import Mesh, vertex_areas
from shape_descriptors.synthetic import cell_surface, smooth_deformation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results"
SCALING_SIZES = [1000, 2000, 4000, 8000, 16000, 32000, 64000]
COARSE_SIZES = [1000, 2000, 4000, 8000]


def best_of(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def write_csv(name, rows):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(rows, columns):
    lines = ["| " + " | ".join(h for h, _ in columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(r) for _, fmt in columns) + " |" for r in rows]
    return "\n".join(lines)


def scaling():
    rows = []
    for target in SCALING_SIZES:
        voxel = np.sqrt(805.0 / target)  # marching-cubes vertex count ~ 805 / voxel**2 for this shape
        a, b = cell_surface(0.0, voxel_size=voxel), cell_surface(0.2, voxel_size=voxel)
        repeats = 5 if a.n_vertices < 20000 else 1
        t_brute, (d_brute, _) = best_of(lambda: nearest_brute(a.vertices, b.vertices), repeats)
        t_tree, (d_tree, _) = best_of(lambda: nearest_kdtree(a.vertices, b.vertices), max(repeats, 3))
        assert np.allclose(d_tree, d_brute, rtol=1e-12, atol=0)
        rows.append({"n_query": a.n_vertices, "n_reference": b.n_vertices,
                     "brute_s": t_brute, "kdtree_s": t_tree, "speedup": t_brute / t_tree})
        print(f"scaling n={a.n_vertices}: brute {t_brute:.3f}s  kdtree {t_tree:.4f}s")
    n = np.array([r["n_query"] * r["n_reference"] for r in rows], float) ** 0.5
    slopes = {m: np.polyfit(np.log(n[2:]), np.log([r[f"{m}_s"] for r in rows][2:]), 1)[0]
              for m in ("brute", "kdtree")}
    return rows, slopes


def exact_chamfer(a: Mesh, b: Mesh) -> float:
    """Area-weighted mean exact point-to-triangle distance, both directions (reference only)."""
    def directed(src, dst):
        tm = trimesh.Trimesh(dst.vertices, dst.faces, process=False)
        _, dist, _ = trimesh.proximity.closest_point(tm, src.vertices)
        return np.average(dist, weights=vertex_areas(src))
    return 0.5 * (directed(a, b) + directed(b, a))


def centered(mesh: Mesh) -> Mesh:
    return Mesh(mesh.vertices - np.average(mesh.vertices, axis=0, weights=vertex_areas(mesh)), mesh.faces)


def real_mesh():
    a = centered(load_mesh(ROOT / "data" / "pair_t1_1.stl"))
    b = centered(smooth_deformation(a, amplitude=0.5))
    exact = exact_chamfer(a, b)
    rows = []

    def add(label, n_points, method, metric, t_coarse, t_compare, d):
        rows.append({"variant": label, "points_per_mesh": n_points, "method": method, "metric": metric,
                     "coarse_grain_s": t_coarse, "compare_s": t_compare, "total_s": t_coarse + t_compare,
                     "chamfer": d.chamfer, "error_vs_exact_pct": 100 * (d.chamfer / exact - 1)})
        print(f"real {label:>6} {method:6} {metric:14}: {t_coarse + t_compare:8.3f}s  chamfer {d.chamfer:.4f}")

    for method, metric, repeats in [("brute", "point_to_plane", 1), ("kdtree", "point_to_plane", 3),
                                    ("kdtree", "point_to_point", 3)]:
        t, d = best_of(lambda: shape_distance(a, b, method=method, metric=metric), repeats)
        add("full", a.n_vertices, method, metric, 0.0, t, d)
    for k in COARSE_SIZES:
        t_c, (ca, cb) = best_of(lambda: (coarse_grain(a, k), coarse_grain(b, k)), 3)
        variants = [("kdtree", "point_to_plane")]
        if k == 4000:
            variants += [("brute", "point_to_plane"), ("kdtree", "point_to_point")]
        for method, metric in variants:
            t, d = best_of(lambda: shape_distance(ca, cb, method=method, metric=metric), 3)
            add("coarse", k, method, metric, t_c, t, d)
    return rows, exact


def time_series(n_frames=10, k=4000):
    frames = [cell_surface(t, voxel_size=0.13) for t in np.linspace(0, 1, n_frames)]
    pairs = [(i, j) for i in range(n_frames) for j in range(i + 1, n_frames)]

    start = time.perf_counter()
    full = np.array([shape_distance(frames[i], frames[j]).chamfer for i, j in pairs])
    t_full = time.perf_counter() - start

    start = time.perf_counter()
    coarse = [coarse_grain(f, k) for f in frames]
    t_coarse_grain = time.perf_counter() - start
    start = time.perf_counter()
    approx = np.array([shape_distance(coarse[i], coarse[j]).chamfer for i, j in pairs])
    t_coarse_compare = time.perf_counter() - start

    result = {
        "frames": n_frames, "pairs": len(pairs),
        "vertices_per_frame_mean": float(np.mean([f.n_vertices for f in frames])),
        "points_per_frame": k,
        "full_kdtree_total_s": t_full,
        "coarse_grain_total_s": t_coarse_grain,
        "coarse_compare_total_s": t_coarse_compare,
        "max_abs_rel_error_pct": float(100 * np.abs(approx / full - 1).max()),
        "spearman": float(spearmanr(full, approx).statistic),
    }
    print("time series", result)
    return result


def plot(rows, slopes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = [r["n_query"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    ink, muted = "#191919", "#666666"
    for key, color, name in [("brute_s", "#257de0", "brute force"), ("kdtree_s", "#f47230", "k-d tree")]:
        y = [r[key] for r in rows]
        ax.plot(n, y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        slope = slopes[key.removesuffix("_s")]
        ax.annotate(f"{name}\nslope {slope:.2f}", (n[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=ink, fontsize=9)
    ax.set(xscale="log", yscale="log", xlabel="vertices per mesh (n)", ylabel="seconds, one-way nearest neighbors")
    ax.set_xlim(right=n[-1] * 3.2)
    ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=muted, labelsize=8)
    ax.xaxis.label.set_color(muted)
    ax.yaxis.label.set_color(muted)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "nn_scaling.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    machine = {"cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")),
                           platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor(),
               "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
               "threads": 1}
    (OUT / "machine.json").write_text(json.dumps(machine, indent=2) + "\n")

    scale_rows, slopes = scaling()
    write_csv("nn_scaling", scale_rows)
    plot(scale_rows, slopes)
    real_rows, exact = real_mesh()
    write_csv("real_mesh", real_rows)
    series = time_series()
    write_csv("time_series", [series])

    summary = [
        f"Machine: {machine['cpu']}, 1 thread, Python {machine['python']}, NumPy {machine['numpy']}, "
        f"SciPy {machine['scipy']}",
        "", "### Nearest-neighbor scaling", "",
        table(scale_rows, [("vertices (n)", lambda r: f"{r['n_query']:,}"),
                           ("brute force", lambda r: f"{r['brute_s']:.3g} s"),
                           ("k-d tree (build + query)", lambda r: f"{r['kdtree_s']:.3g} s"),
                           ("speedup", lambda r: f"{r['speedup']:,.0f}x")]),
        "", f"Log-log slope (n >= 4k): brute force {slopes['brute']:.2f}, k-d tree {slopes['kdtree']:.2f}",
        "", f"### Real mesh vs deformed copy (exact mean surface distance {exact:.4f})", "",
        table(real_rows, [("points per mesh", lambda r: f"{r['points_per_mesh']:,}"),
                          ("search", lambda r: r["method"]),
                          ("distance", lambda r: r["metric"].replace("_", "-")),
                          ("coarse-grain (A + B)", lambda r: f"{r['coarse_grain_s']:.2f} s" if r["coarse_grain_s"] else "-"),
                          ("compare", lambda r: f"{r['compare_s']:.3g} s"),
                          ("chamfer", lambda r: f"{r['chamfer']:.4f}"),
                          ("error vs exact", lambda r: f"{r['error_vs_exact_pct']:+.1f} %")]),
        "", "### Time series, all pairs", "",
        f"{series['frames']} frames, {series['pairs']} pairs, ~{series['vertices_per_frame_mean']:,.0f} vertices "
        f"per frame, coarse-grained to {series['points_per_frame']:,} points.",
        f"Full resolution + k-d tree: {series['full_kdtree_total_s']:.1f} s. "
        f"Coarse: {series['coarse_grain_total_s']:.1f} s coarse-graining + {series['coarse_compare_total_s']:.2f} s "
        f"comparing. Largest difference in chamfer {series['max_abs_rel_error_pct']:.2f} %, "
        f"Spearman rank correlation {series['spearman']:.4f}.",
    ]
    (OUT / "summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
