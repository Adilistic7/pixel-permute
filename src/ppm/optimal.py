"""Day-6 optimal reference (doc §4): exact assignment on small grids.

Only ``experiments/`` and ``tests/`` may import this module; ``cli.py`` and the
GUI must never touch it (doc §10.6). Runtime deps stay at numpy/Pillow/numba.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

MAX_SIDE = 32  # n <= 1024 -> 8.4 MB int64 matrix (doc §4.1)


def _grid_axes(side: int) -> tuple[np.ndarray, np.ndarray]:
    pos_x = np.tile(np.arange(side, dtype=np.int64), side)
    pos_y = np.repeat(np.arange(side, dtype=np.int64), side)
    return pos_x, pos_y


def build_cost_matrix(
    source: np.ndarray,
    target: np.ndarray,
    *,
    proximity: int = 13,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """(n, n) int64 matrix M[t, s] equal to ``mapping.cost`` for every pair (doc §4.1)."""
    src = np.asarray(source)
    tgt = np.asarray(target)
    if src.shape != tgt.shape:
        raise ValueError(f"source shape {src.shape} != target shape {tgt.shape}")
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"image shape {src.shape} != (side, side, 3)")

    side = int(src.shape[0])
    n = side * side
    w = np.full(n, 255, dtype=np.int64) if weights is None else np.asarray(weights, dtype=np.int64).ravel()
    if w.shape != (n,):
        raise ValueError(f"weights shape {w.shape} != ({n},)")

    s = src.reshape(n, 3).astype(np.int64)
    t = tgt.reshape(n, 3).astype(np.int64)

    # Σ_c (T[t,c] − S[s,c])² expanded to keep peak memory at O(n²) instead of O(3n²).
    tt = np.sum(t * t, axis=1)
    ss = np.sum(s * s, axis=1)
    color = tt[:, None] + ss[None, :] - 2 * (t @ s.T)
    color *= w[:, None]

    pos_x, pos_y = _grid_axes(side)
    dx = pos_x[:, None] - pos_x[None, :]
    dy = pos_y[:, None] - pos_y[None, :]
    d = dx * dx + dy * dy
    spatial = (int(proximity) * d) * (int(proximity) * d)

    return color + spatial


def optimal_assignment(
    source: np.ndarray,
    target: np.ndarray,
    *,
    proximity: int = 13,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Return ``(a_opt int32, J_opt int)``; ``a_opt[t] = s`` matches the assignment contract.

    float64 inside ``linear_sum_assignment`` is exact here: the largest single
    cell is 1.7586e11 and the largest total is 1.80e14, both below 2⁵³ (doc §4.2).
    """
    side = int(np.asarray(source).shape[0])
    if side > MAX_SIDE:
        raise ValueError(
            f"optimal_assignment supports side <= {MAX_SIDE}, got side={side} (n={side * side}); "
            "the exact solver is for small grids only"
        )

    n = side * side
    matrix = build_cost_matrix(source, target, proximity=proximity, weights=weights)
    _, col = linear_sum_assignment(matrix)
    a_opt = np.asarray(col, dtype=np.int32)
    j_opt = int(matrix[np.arange(n), a_opt].sum())
    return a_opt, j_opt
