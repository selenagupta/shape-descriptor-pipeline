"""Nearest-neighbor search: brute force vs k-d tree, same interface and results."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

# Cap on the (chunk x m) distance block held in memory: 2**24 float64 = 128 MB.
_MAX_BLOCK = 2**24


def nearest_brute(query: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to, and index of, the nearest reference point for every query point.

    Computes all n x m distances (vectorized, in row chunks to bound memory):
    O(n m) time.
    """
    query, reference = np.asarray(query, float), np.asarray(reference, float)
    chunk = max(1, _MAX_BLOCK // len(reference))
    dist = np.empty(len(query))
    idx = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), chunk):
        block = cdist(query[start : start + chunk], reference, "sqeuclidean")
        nearest = block.argmin(axis=1)
        idx[start : start + chunk] = nearest
        dist[start : start + chunk] = np.sqrt(block[np.arange(len(block)), nearest])
    return dist, idx


def nearest_kdtree(
    query: np.ndarray, reference: np.ndarray, *, workers: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Same result as :func:`nearest_brute`, using a k-d tree on the reference points.

    Build O(m log m), then O(log m) per query for well-spread 3D points:
    O((n + m) log m) in total. Exact (no approximation, ``eps=0``).
    """
    tree = cKDTree(np.asarray(reference, float))
    dist, idx = tree.query(np.asarray(query, float), k=1, workers=workers)
    return dist, idx.astype(np.int64)


METHODS = {"brute": nearest_brute, "kdtree": nearest_kdtree}
