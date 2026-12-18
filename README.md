# shape-descriptor-pipeline

Fast comparison and description of 3D surface meshes, such as the same cell segmented at consecutive time points of a 4D microscopy movie. Three parts:

- **Equal-area coarse-graining:** resample each surface to `k` points that each stand for the same surface area, so density no longer depends on the mesher.
- **k-d tree nearest-neighbor search** (`scipy.spatial.cKDTree`) in place of brute-force pairwise distances.
- **Spherical-harmonic shape descriptors:** a fixed-length coefficient vector per shape, fitted to the equal-area points.

This is a clean re-implementation of an approach I used for 3D cell-shape comparison in microscopy data (Aug–Dec 2024). `data/pair_t1_1.stl` is one real time point from that work: two touching cells, 61,678 vertices, 123,348 triangles. Everything else runs on synthetic meshes.

## Problem

Segmentation followed by marching cubes gives closed meshes with 10⁴–10⁵ vertices and uneven triangles: anisotropic voxels, slivers, dense patches. In the sample mesh, the area per vertex varies 39-fold.

Comparing two shapes means finding, for every point on one surface, the nearest point on the other:

- **Cost:** brute force is O(nm). At 62k vertices that is 3.8 × 10⁹ distances per direction.
- **Bias:** raw vertices sample the surface unevenly, so averages over them reflect the mesher, not the shape.

## Approach

```
mesh ──► split into connected components (one per cell)
     ──► subdivide large triangles (surface unchanged)
     ──► area-weighted k-d partition into k equal-area patches
     ──► one point per patch: on the surface, with its area and normal
     ──► align centroids ──► k-d tree nearest neighbors, both directions
     ──► point-to-plane distances ──► area-weighted mean (chamfer) and max (Hausdorff)
```

**Coarse-graining** (`coarse_grain`) works like building a k-d tree, but it splits at the *area* median instead of the point-count median. Elements are cut along their longest axis, recursively, until each leaf holds A/k of the area.

- Patch areas come out equal to about 1 % (coefficient of variation).
- Each patch is represented by the element center nearest its area-weighted mean, so every point lies exactly on the input triangles.
- Each connected component is partitioned on its own. Before this was added, patches straddled the contact zone of the two cells in the sample mesh and averaged opposite normals: the 95th-percentile normal error was 40°, against 6° after the fix.

**Nearest neighbors** (`nearest_kdtree`, `nearest_brute`) share one interface. The brute-force path is vectorized `cdist` in row chunks, which bounds memory to 128 MB. The k-d tree is exact (`eps=0`). Both return identical results, and tests check this.

**Distance** (`shape_distance`): for each point, the distance to the tangent plane at its nearest neighbor on the other surface, the same idea as point-to-plane ICP. Point-to-point distance never drops below about half the point spacing, so it inflates when the points are coarse. Point-to-plane removes the in-plane part. `metric="point_to_point"` is still available.

## Complexity

| Step | Brute force | This pipeline |
|---|---|---|
| Nearest neighbors, n queries vs m points | O(nm) | build O(m log m), query O(n log m) expected |
| Coarse-graining, N elements into k patches | none | O(N log N log k), once per mesh |
| Comparing two coarse surfaces | O(k²) | O(k log k) |

For well-spread points in low dimensions, a k-d tree query visits O(log m) nodes on average. Surface points in 3D, low-dimensional and fairly evenly spread, are a benign case.

## Results

All numbers below were measured in this repo with `benchmarks/run_benchmarks.py` on an Intel Xeon @ 2.10 GHz, single-threaded, Python 3.13, NumPy 2.2, SciPy 1.15. Raw CSVs are in `benchmarks/results/`.

### Nearest-neighbor scaling (synthetic marching-cubes cells)

![Brute force vs k-d tree runtime, log-log](docs/nn_scaling.png)

| Vertices (n) | Brute force | k-d tree (build + query) | Speedup |
|---|---|---|---|
| 1,018 | 0.00214 s | 0.000634 s | 3x |
| 4,036 | 0.0651 s | 0.00297 s | 22x |
| 16,014 | 0.995 s | 0.0126 s | 79x |
| 63,934 | 19 s | 0.0924 s | 205x |

Log-log slopes are 2.07 for brute force (quadratic) and 1.29 for the k-d tree.

### Real mesh vs a deformed copy

The second "frame" is `pair_t1_1.stl` under a smooth random deformation (only one time point is published). The reference is the exact mean point-to-triangle distance, 0.1620.

| Points per mesh | Search | Distance | Coarse-grain (A + B) | Compare | Error vs exact |
|---|---|---|---|---|---|
| 61,678 | brute | point-to-plane | – | 34.1 s | +0.1 % |
| 61,678 | k-d tree | point-to-plane | – | 0.183 s | +0.1 % |
| 61,678 | k-d tree | point-to-point | – | 0.203 s | +15.2 % |
| 1,000 | k-d tree | point-to-plane | 0.40 s | 0.0011 s | +3.1 % |
| 4,000 | k-d tree | point-to-plane | 1.07 s | 0.0064 s | +1.8 % |
| 4,000 | k-d tree | point-to-point | 1.07 s | 0.0054 s | +76.2 % |
| 8,000 | k-d tree | point-to-plane | 2.52 s | 0.0171 s | +0.9 % |

### Time series, all pairs

There are 10 synthetic frames of about 50k vertices each, giving 45 pairs.

- Full resolution with the k-d tree: 8.9 s.
- Coarse-grained to 4,000 points: 6.0 s to coarse-grain plus 0.32 s to compare.
- The two agree to within 0.07 % on every pair, and the rank correlation is 1.0.

### What the numbers say

- **The k-d tree does the heavy lifting.** At 62k vertices it takes a comparison from 34 s to 0.18 s with an identical result.
- **Coarse-graining is a one-time cost per mesh** (about 0.2–1.3 s). After it, a comparison takes milliseconds.
  - It pays off when each frame is compared many times: all pairs, clustering, or descriptor fits. With all pairs, the break-even here is about 8 frames.
  - It also fixes the resolution across frames and cuts storage about 15x.
  - For a single pair at this size, the k-d tree on the full mesh is faster.
- **The distance metric matters more than the resolution.** At 4,000 points, point-to-plane stays within 2 % of the exact distance, while point-to-point is off by 76 %.

## Spherical-harmonic shape descriptors

If every ray from a closed surface's centroid crosses the surface once (the surface is star-shaped), the surface is fully described by its radius as a function of direction, r(θ, φ). `fit_harmonics` expands r(θ, φ) in real spherical harmonics up to degree l_max. That gives (l_max + 1)² coefficients per shape, a fixed-length feature vector.

- **Weights:** the fit is least squares over the sphere of directions. Each point is weighted by the solid angle its patch covers, area · cos(normal, ray) / r². The equal-area points and normals from `coarse_grain` give these weights directly, so the coefficients don't depend on tessellation. A test checks this: isotropic and 3x anisotropic voxels agree to within 0.5 % of c₀₀.
- **Alignment:** each shape is rotated into its principal axes, with the long axis as the polar axis. Elongation then lands in c₂,₀, and coefficients can be compared across shapes. The power per degree, P_l = Σ_m c_lm², doesn't change under rotation and needs no alignment.
- **Touching cells:** the faces where the two cells meet lie inside the pair and face its centroid, so about 4 % of the pair's area isn't star-shaped. `outer_envelope` drops every point within `contact_distance` of the other cell, using another k-d tree query. A distance of 0.8 removes 18 % of the area and leaves a star-shaped outer surface. Each cell on its own is star-shaped.

![Input pair and its expansions at l ≤ 2, 4 and 10](docs/sh_reconstruction.png)

![Coefficient shares for l ≤ 3, and RMS fit error vs degree](docs/sh_coefficients.png)

Results on the pair's outer surface (8,000 points, `examples/spherical_harmonics.py`):

- c₀₀ dominates the coefficient norm (share 0.97), giving a mean radius of 9.0.
- Next come c₂,₀ (0.22, elongation) and c₂,₂ (0.09, a flattened cross-section).
- l ≤ 2 already shows the waisted two-cell shape, with an RMS radius error of 0.87. At l ≤ 10 the error drops to 0.13.

### Rendered in Blender (`blender/render_harmonics.py`)

`shape-harmonics --meshes DIR` writes the input and its expansions as PLY meshes in the shape's principal-axis frame (long axis up), each expansion colored by its signed distance to the input surface: point-to-plane distance to the nearest of the fitted points, found with the k-d tree. `blender/render_harmonics.py` sets them side by side in Blender (Cycles, orthographic camera) with labels and a color bar.

![The pair and its expansions at l ≤ 2, 4 and 10 in Blender, colored by distance to the input](docs/sh_blender.png)

The mean distance to the input is 0.54 at l ≤ 2, 0.28 at l ≤ 4 and 0.08 at l ≤ 10. What remains at l ≤ 10 is mostly the crease where the two cells meet (the red line): the expansion bridges over it, since the points next to the contact are left out of the fit.

## Validation (`tests/`, 34 tests, about 20 s)

- The k-d tree matches brute force: same indices on random points, and same distances on mesh vertices, where grid ties make indices ambiguous.
- Patch areas are equal (CV < 2 %), they sum to the mesh area, and every point lies on the input surface.
- Each cell gets points in proportion to its area.
- Results don't depend on tessellation: the same shape meshed with isotropic and with 3x anisotropic voxels gives the same area-weighted second moments after coarse-graining. The raw vertex sets do not.
- On the real mesh, the coarse distance at 4,000 points stays within 3 % of full resolution, and time-series rankings are preserved (Spearman > 0.99).
- The spherical-harmonic basis is orthonormal (checked by Gauss–Legendre quadrature). A mesh built from known coefficients is recovered to within 0.2 % of c₀₀.
- The power spectrum doesn't change under a random rotation, and neither do the aligned coefficients.
- c₂,₀ grows steadily as the synthetic cell elongates.
- The mesh export's signed distance is +0.5 for a sphere 0.5 outside a sphere and −1.0 for one 1.0 inside, the color map is white at 0 and saturates at ±limit, and the meshes are written centered, long axis along z, with a color per vertex.

## Usage

```bash
poetry install
poetry run pytest
poetry run python benchmarks/run_benchmarks.py     # about 2 min

poetry run shape-compare a.stl b.stl --points 4000 --save-mat coarse.mat
poetry run shape-harmonics data/pair_t1_1.stl --contact-distance 0.8 --l-max 3 --save-mat sh.mat
poetry run shape-harmonics data/pair_t1_1.stl --per-cell
poetry run python examples/spherical_harmonics.py  # figures above

# Blender render: meshes from shape-harmonics, then bpy (pip install bpy, or Blender's own Python)
poetry run shape-harmonics data/pair_t1_1.stl --contact-distance 0.8 --l-max 10 --meshes out/sh
python blender/render_harmonics.py out/sh/surface_meshes.json -o docs/sh_blender.png
# or inside Blender: blender -b -P blender/render_harmonics.py -- out/sh/surface_meshes.json -o docs/sh_blender.png
```

With Docker: `docker build -t shape-descriptors .`, then `docker run --rm -v "$PWD/data:/data" shape-descriptors shape-harmonics /data/pair_t1_1.stl --per-cell`. `--build-arg WITH_BLENDER=1` adds bpy for the render.

`--save-mat` writes the coarse points, areas and normals, or the coefficients, for MATLAB.

```python
from shape_descriptors import coarse_grain, fit_harmonics, load_mesh, shape_distance

a, b = load_mesh("t1.stl"), load_mesh("t2.stl")
d = shape_distance(coarse_grain(a, 4000), coarse_grain(b, 4000))
print(d.chamfer, d.hausdorff)

fit = fit_harmonics(coarse_grain(a, 8000), l_max=3)
print(fit.coefficients, fit.power_spectrum(), fit.rms_residual)
```

Use `coarse_grain(mesh, area_per_point=0.4)` to fix the density instead of the count, so that larger cells get more points.

## Layout

```
src/shape_descriptors/
  mesh.py        Mesh, per-vertex areas and normals, components, loading
  coarsen.py     equal-area coarse-graining
  neighbors.py   brute-force and k-d tree nearest neighbors
  compare.py     chamfer / Hausdorff shape distance
  harmonics.py   spherical-harmonic fit, power spectrum, outer envelope of touching cells
  synthetic.py   marching-cubes test cells, smooth deformations
  cli.py         shape-compare
  cli_harmonics.py  shape-harmonics
  render_meshes.py  expansions as PLY meshes colored by distance, for Blender
blender/         render_harmonics.py (Blender render of the expansions)
benchmarks/      run_benchmarks.py and results/
examples/        spherical_harmonics.py (figures)
data/            pair_t1_1.stl
```

## Limitations

- **Thin folds:** patches are cut by planes, so a patch can wrap a fold thinner than the patch size. Choose k so that patches are smaller than the thinnest feature.
- **Hausdorff:** the max distance is more sensitive to resolution than the mean. Compute it at full resolution if it matters.
- **Alignment for distances:** `shape_distance` only aligns centroids. There is no rotational registration (ICP).
- **Star-shaped surfaces only:** the radial expansion needs every ray from the centroid to cross the surface once. `non_star_fraction` reports how much area breaks this. Strongly bent or branched shapes need a parametric expansion (SPHARM style) instead.
