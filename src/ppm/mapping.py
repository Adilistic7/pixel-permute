"""Pixel mapping algorithms.

assignment is the single algorithm contract:
    assignment[t] = s  ->  target cell t takes the color of source pixel s
It must be a permutation of 0..n-1.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .color import luminance
from .fast import MASK, numba_available, swap_generation, swap_generation_py


def rank_assignment(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return (n,) int32 permutation pairing equal luminance ranks."""
    if source.shape != target.shape:
        raise ValueError(f"source/target shape mismatch: {source.shape} vs {target.shape}")

    src_lum = luminance(source).ravel()
    tgt_lum = luminance(target).ravel()
    n = src_lum.size

    src_order = np.argsort(src_lum, kind="stable")
    tgt_order = np.argsort(tgt_lum, kind="stable")

    assignment = np.empty(n, dtype=np.int32)
    assignment[tgt_order] = src_order
    return assignment


def apply_assignment(source: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    """Fill (N, N, 3) target grid with source pixels according to assignment."""
    side = source.shape[0]
    n = side * side
    assignment = np.asarray(assignment)
    if assignment.shape != (n,):
        raise ValueError(f"assignment shape {assignment.shape} != ({n},)")

    flat = source.reshape(-1, 3)
    return flat[assignment].reshape(side, side, 3)


def cost(t, s, sx, sy, sr, sg, sb, tx, ty, tr, tg, tb, w, p):
    """Per-pair cost, scalar and int-only (doc 3.2).

    t: target cell index; s: source pixel index.
    sx/sy, tx/ty: per-index coordinates; sr/sg/sb, tr/tg/tb: per-index channels;
    w: per-cell importance mask; p: proximity importance.
    The spatial term is quartic: (p * d^2)^2, never simplified to p^2 * d^2.
    """
    dr = tr[t] - sr[s]
    dg = tg[t] - sg[s]
    db = tb[t] - sb[s]
    c = w[t] * (dr * dr + dg * dg + db * db)
    dx = tx[t] - sx[s]
    dy = ty[t] - sy[s]
    d = dx * dx + dy * dy
    return c + (p * d) * (p * d)


def max_dist_at(side: int, gen: int) -> int:
    """Window radius used by generation ``gen`` (1-based), per the ×0.99 decay."""
    dist = side
    for _ in range(max(0, gen - 1)):
        dist = max(2, int(dist * 0.99))
    return dist


def expected_gens(side: int) -> int:
    """Estimated generation count before the window falls below 4 (progress bar only)."""
    return max(1, int(np.ceil(np.log(4.0 / side) / np.log(0.99))))


def _grid_axes(side: int) -> tuple[np.ndarray, np.ndarray]:
    pos_x = np.tile(np.arange(side, dtype=np.int64), side)
    pos_y = np.repeat(np.arange(side, dtype=np.int64), side)
    return pos_x, pos_y


def total_cost(
    assignment: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None = None,
    proximity: int = 13,
) -> int:
    """Vectorized exact total cost; must equal the sum of scalar ``cost`` over all cells."""
    side = source.shape[0]
    n = side * side
    a = np.asarray(assignment, dtype=np.int64)
    if a.shape != (n,):
        raise ValueError(f"assignment shape {a.shape} != ({n},)")

    pos_x, pos_y = _grid_axes(side)
    src = source.reshape(-1, 3).astype(np.int64)
    tgt = target.reshape(-1, 3).astype(np.int64)
    w = np.full(n, 255, dtype=np.int64) if weights is None else np.asarray(weights, dtype=np.int64)
    if w.shape != (n,):
        raise ValueError(f"weights shape {w.shape} != ({n},)")

    dr = tgt[:, 0] - src[a, 0]
    dg = tgt[:, 1] - src[a, 1]
    db = tgt[:, 2] - src[a, 2]
    color = w * (dr * dr + dg * dg + db * db)

    dx = pos_x - pos_x[a]
    dy = pos_y - pos_y[a]
    d = dx * dx + dy * dy
    spatial = (int(proximity) * d) * (int(proximity) * d)

    return int(np.sum(color) + np.sum(spatial))


def _pick_engine(engine: str):
    """Return the per-generation kernel for ``engine`` (doc 4)."""
    if engine not in ("auto", "numba", "py"):
        raise ValueError(f"engine must be 'auto', 'numba' or 'py', got {engine!r}")
    if engine == "numba":
        if not numba_available():
            raise RuntimeError("engine='numba' requested but numba is not installed; pip install 'numba>=0.59'")
        return swap_generation
    if engine == "auto":
        return swap_generation if numba_available() else swap_generation_py
    return swap_generation_py


def swap_assignment(
    source: np.ndarray,
    target: np.ndarray,
    *,
    proximity: int = 13,
    swaps_per_pixel: int = 8,
    seed: int = 0,
    max_gen: int | None = None,
    init: str = "identity",
    weights: np.ndarray | None = None,
    engine: str = "auto",
    on_gen: Callable[[int, np.ndarray, int], None] | None = None,
) -> np.ndarray:
    """2-opt pairwise-swap search with square-window annealing (doc 3.3-3.5).

    Returns an (n,) int32 permutation. Each accepted swap strictly lowers the
    sum of the two touched cells, so the total cost is non-increasing.

    ``engine`` selects the per-generation kernel: ``"py"`` (portable reference),
    ``"numba"`` (accelerated) or ``"auto"`` (numba when installed, else py).
    Both engines consume the same splitmix64 stream, so their results are
    bit-identical. The outer loop (gen counter, window decay, termination,
    ``on_gen``) stays in Python and is unchanged from Day-2.
    """
    if source.shape != target.shape:
        raise ValueError(f"source/target shape mismatch: {source.shape} vs {target.shape}")
    side = source.shape[0]
    n = side * side
    if side < 2:
        raise ValueError(f"side too small for swap search: {side}")
    if swaps_per_pixel < 1:
        raise ValueError(f"swaps_per_pixel must be >= 1, got {swaps_per_pixel}")
    if init not in ("identity", "rank"):
        raise ValueError(f"init must be 'identity' or 'rank', got {init!r}")

    gen_fn = _pick_engine(engine)

    pos_x_arr, pos_y_arr = _grid_axes(side)
    src = source.reshape(-1, 3).astype(np.int64)
    tgt = target.reshape(-1, 3).astype(np.int64)

    if weights is None:
        w = np.full(n, 255, dtype=np.int64)
    else:
        w = np.asarray(weights, dtype=np.int64)
        if w.shape != (n,):
            raise ValueError(f"weights shape {w.shape} != ({n},)")
        if int(w.min()) < 1 or int(w.max()) > 255:
            raise ValueError("weights must be in [1, 255]")

    sx = pos_x_arr
    sy = pos_y_arr
    tx = sx  # target cells live on the same grid
    ty = sy
    sr, sg, sb = src[:, 0].copy(), src[:, 1].copy(), src[:, 2].copy()
    tr, tg, tb = tgt[:, 0].copy(), tgt[:, 1].copy(), tgt[:, 2].copy()
    p = int(proximity)

    if init == "rank":
        a = rank_assignment(source, target)
    else:
        a = np.arange(n, dtype=np.int32)

    state = int(seed) & MASK
    max_dist = side
    gen = 0
    attempts = int(swaps_per_pixel) * n

    while True:
        gen += 1
        state, swapped = gen_fn(
            a,
            state,
            max_dist,
            n,
            side,
            p,
            sx,
            sy,
            sr,
            sg,
            sb,
            tx,
            ty,
            tr,
            tg,
            tb,
            w,
            attempts,
        )

        if on_gen is not None:
            on_gen(gen, a, swapped)
        if max_dist < 4 and swapped < 10:
            break
        max_dist = max(2, int(max_dist * 0.99))
        if max_gen is not None and gen >= max_gen:
            break

    return np.asarray(a, dtype=np.int32)
