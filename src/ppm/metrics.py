"""Day-6 canonical metrics (doc §3): the single source of truth for every number.

Pure numpy, float64, no scipy/PIL filtering. ``evaluate`` calls
``mapping.apply_assignment`` and ``mapping.total_cost`` so that the reporting
layer never re-implements the cost or the render.
"""

from __future__ import annotations

import numpy as np

from .mapping import apply_assignment, total_cost

HI_T = 200  # high-importance region threshold (w >= 200)
LO_T = 100  # low-importance region threshold (w < 100)
VAR_EPS = 1e-12
PSNR_MAX = 255.0


def sigma_low(side: int) -> float:
    """Low-frequency blur scale: σ_low = max(1.0, side / 16) (doc §3.1)."""
    if side < 1:
        raise ValueError(f"side must be >= 1, got {side}")
    return max(1.0, side / 16.0)


def luma(img: np.ndarray) -> np.ndarray:
    """Rec.601 luminance of an (H, W, 3) uint8 image, computed in float64."""
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"image shape {arr.shape} != (H, W, 3)")
    f = arr.astype(np.float64)
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def gaussian_kernel(sigma: float) -> np.ndarray:
    """Normalized 1D Gaussian kernel, radius ceil(3σ) (doc §3.1)."""
    sigma = float(sigma)
    if not sigma > 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    r = int(np.ceil(3.0 * sigma))
    t = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(t * t) / (2.0 * sigma * sigma))
    return k / k.sum()


def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with reflect borders, pure numpy (doc §3.1)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"blur input must be 2D, got shape {a.shape}")
    k = gaussian_kernel(sigma)
    r = k.size // 2
    h, w = a.shape
    if r == 0:
        return a.copy()

    rows = np.zeros_like(a)
    padded = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    for i, weight in enumerate(k):
        rows += weight * padded[:, i : i + w]

    padded = np.pad(rows, ((r, r), (0, 0)), mode="reflect")
    out = np.zeros_like(a)
    for i, weight in enumerate(k):
        out += weight * padded[i : i + h, :]
    return out


def low_band(img: np.ndarray, side: int | None = None) -> np.ndarray:
    """L(I) = gaussian_blur(luma(I), σ_low)."""
    gray = luma(img)
    return gaussian_blur(gray, sigma_low(gray.shape[0] if side is None else side))


def high_band(img: np.ndarray, side: int | None = None) -> np.ndarray:
    """H(I) = luma(I) − L(I)."""
    gray = luma(img)
    return gray - gaussian_blur(gray, sigma_low(gray.shape[0] if side is None else side))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation; 0.0 when either side has variance < 1e-12 (doc §3.2)."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size:
        raise ValueError(f"pearson size mismatch: {x.size} != {y.size}")
    if x.size < 2:
        return 0.0
    dx = x - x.mean()
    dy = y - y.mean()
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    if sxx / x.size < VAR_EPS or syy / y.size < VAR_EPS:
        return 0.0
    return float(np.dot(dx, dy) / np.sqrt(sxx * syy))


def psnr(result: np.ndarray, target: np.ndarray) -> float:
    """10·log10(255² / MSE); +inf when the two images are identical."""
    a = np.asarray(result, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"psnr shape mismatch: {a.shape} != {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(PSNR_MAX * PSNR_MAX / mse))


def dual_band(source: np.ndarray, target: np.ndarray, result: np.ndarray) -> dict:
    """Day-2 metrics, canonical form (doc §3.2)."""
    side = int(np.asarray(result).shape[0])
    low_align = pearson(low_band(result, side), low_band(target, side))
    high_retain = pearson(high_band(result, side), high_band(source, side))
    return {
        "low_align": low_align,
        "high_retain": high_retain,
        "psnr": psnr(result, target),
    }


def displacement_map(assignment: np.ndarray, side: int) -> np.ndarray:
    """Per-cell Euclidean grid distance between a target cell and the pixel it shows."""
    n = side * side
    a = np.asarray(assignment, dtype=np.int64)
    if a.shape != (n,):
        raise ValueError(f"assignment shape {a.shape} != ({n},)")
    pos_x = np.tile(np.arange(side, dtype=np.int64), side)
    pos_y = np.repeat(np.arange(side, dtype=np.int64), side)
    inv = np.empty(n, dtype=np.int64)
    inv[a] = np.arange(n, dtype=np.int64)
    dx = pos_x[inv] - pos_x
    dy = pos_y[inv] - pos_y
    return np.sqrt((dx * dx + dy * dy).astype(np.float64))


def displacement_stats(assignment: np.ndarray, side: int) -> dict:
    """Displacement summary in cells (doc §3.3)."""
    disp = displacement_map(assignment, side)
    return {
        "mean_disp": float(disp.mean()),
        "max_disp": float(disp.max()),
        "disp_p95": float(np.percentile(disp, 95)),
        "mean_disp_norm": float(disp.mean() / side),
    }


def weight_region_stats(
    source: np.ndarray,
    target: np.ndarray,
    result: np.ndarray,
    weights: np.ndarray | None,
    side: int,
    *,
    assignment: np.ndarray | None = None,
) -> dict:
    """Day-3 metrics on the high/low importance regions (doc §3.4)."""
    if weights is None:
        return {
            "frac_w_ge200": None,
            "low_align_hi": None,
            "high_retain_lo": None,
            "mean_disp_hi": None,
        }

    w = np.asarray(weights, dtype=np.int64).ravel()
    n = side * side
    if w.shape != (n,):
        raise ValueError(f"weights shape {w.shape} != ({n},)")

    hi = w >= HI_T
    lo = w < LO_T

    l_res = low_band(result, side)
    l_tgt = low_band(target, side)
    h_res = high_band(result, side)
    h_src = high_band(source, side)

    if hi.any():
        low_align_hi = pearson(l_res.ravel()[hi], l_tgt.ravel()[hi])
        mean_disp_hi = (
            float(displacement_map(assignment, side)[hi].mean()) if assignment is not None else None
        )
    else:
        low_align_hi = None
        mean_disp_hi = None

    high_retain_lo = pearson(h_res.ravel()[lo], h_src.ravel()[lo]) if lo.any() else None

    return {
        "frac_w_ge200": float(np.mean(hi)),
        "low_align_hi": low_align_hi,
        "high_retain_lo": high_retain_lo,
        "mean_disp_hi": mean_disp_hi,
    }


def evaluate(
    source: np.ndarray,
    target: np.ndarray,
    assignment: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    proximity: int = 13,
) -> dict:
    """Full metric record (doc §3.5); the only entry point used by CLI/GUI/experiments."""
    src = np.asarray(source)
    tgt = np.asarray(target)
    if src.shape != tgt.shape:
        raise ValueError(f"source shape {src.shape} != target shape {tgt.shape}")
    side = int(src.shape[0])
    a = np.asarray(assignment, dtype=np.int32)

    result = apply_assignment(src, a)

    record: dict = {"total_cost": int(total_cost(a, src, tgt, weights=weights, proximity=proximity))}
    record.update(dual_band(src, tgt, result))
    record.update(displacement_stats(a, side))
    record.update(weight_region_stats(src, tgt, result, weights, side, assignment=a))
    return record
