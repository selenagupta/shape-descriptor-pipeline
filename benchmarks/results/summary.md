Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 1 thread, Python 3.13.18, NumPy 2.2.6, SciPy 1.15.3

### Nearest-neighbor scaling

| vertices (n) | brute force | k-d tree (build + query) | speedup |
|---|---|---|---|
| 1,018 | 0.00214 s | 0.000634 s | 3x |
| 2,020 | 0.0105 s | 0.00134 s | 8x |
| 4,036 | 0.0651 s | 0.00297 s | 22x |
| 7,992 | 0.23 s | 0.00565 s | 41x |
| 16,014 | 0.995 s | 0.0126 s | 79x |
| 31,966 | 4.52 s | 0.0438 s | 103x |
| 63,934 | 19 s | 0.0924 s | 205x |

Log-log slope (n >= 4k): brute force 2.07, k-d tree 1.29

### Real mesh vs deformed copy (exact mean surface distance 0.1620)

| points per mesh | search | distance | coarse-grain (A + B) | compare | chamfer | error vs exact |
|---|---|---|---|---|---|---|
| 61,678 | brute | point-to-plane | - | 34.1 s | 0.1622 | +0.1 % |
| 61,678 | kdtree | point-to-plane | - | 0.183 s | 0.1622 | +0.1 % |
| 61,678 | kdtree | point-to-point | - | 0.203 s | 0.1867 | +15.2 % |
| 1,000 | kdtree | point-to-plane | 0.40 s | 0.00109 s | 0.1669 | +3.1 % |
| 2,000 | kdtree | point-to-plane | 0.60 s | 0.00211 s | 0.1666 | +2.8 % |
| 4,000 | kdtree | point-to-plane | 1.07 s | 0.00641 s | 0.1649 | +1.8 % |
| 4,000 | brute | point-to-plane | 1.07 s | 0.129 s | 0.1649 | +1.8 % |
| 4,000 | kdtree | point-to-point | 1.07 s | 0.00544 s | 0.2855 | +76.2 % |
| 8,000 | kdtree | point-to-plane | 2.52 s | 0.0171 s | 0.1634 | +0.9 % |

### Time series, all pairs

10 frames, 45 pairs, ~49,573 vertices per frame, coarse-grained to 4,000 points.
Full resolution + k-d tree: 8.9 s. Coarse: 6.0 s coarse-graining + 0.32 s comparing. Largest difference in chamfer 0.07 %, Spearman rank correlation 1.0000.
