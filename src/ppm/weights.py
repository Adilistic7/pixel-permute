"""Day-3: automatic importance weights (edge energy + center prior).

Pure numpy + PIL, fully deterministic (no randomness).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .color import luminance

EDGE_W = 0.65
CENTER_W = 0.35
GAMMA = 0.7
CENTER_SIGMA = 0.6
W_MIN = 64
BLUR_SIGMA = 4.0


def _blur(gray: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    """Low-pass first, so fine noise is not mistaken for structure."""
    img = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    pil = Image.fromarray(img, mode="L").filter(ImageFilter.GaussianBlur(radius=float(sigma)))
    return np.asarray(pil, dtype=np.float64)


def _sobel_mag(g: np.ndarray) -> np.ndarray:
    p = np.pad(g, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.sqrt(gx * gx + gy * gy)


def build_weights(
    target: np.ndarray,
    *,
    strength: float = 0.8,
    w_min: int = W_MIN,
    gamma: float = GAMMA,
    center_sigma: float = CENTER_SIGMA,
    edge_weight: float = EDGE_W,
    center_weight: float = CENTER_W,
    blur_sigma: float = BLUR_SIGMA,
) -> np.ndarray:
    """Return (S*S,) int64 weights in [1, 255]; strength=0 gives all 255."""
    if target.ndim != 3 or target.shape[2] != 3:
        raise ValueError(f"target must be (S, S, 3), got {target.shape}")
    side = target.shape[0]
    if target.shape[1] != side:
        raise ValueError(f"target must be square, got {target.shape}")
    if side < 2:
        raise ValueError(f"target side too small: {side}")

    strength = float(np.clip(strength, 0.0, 1.0))
    w_min = int(np.clip(w_min, 1, 254))
    gamma = float(gamma) if gamma > 0 else GAMMA
    center_sigma = float(center_sigma) if center_sigma > 0 else CENTER_SIGMA

    gray = luminance(target)

    mag = _sobel_mag(_blur(gray, blur_sigma))
    hi = float(np.percentile(mag, 95))
    g = np.clip(mag / hi, 0.0, 1.0) if hi > 1e-6 else np.zeros_like(mag)

    yy, xx = np.mgrid[0:side, 0:side]
    half = (side - 1) / 2.0
    cx = (xx - half) / half
    cy = (yy - half) / half
    center = np.exp(-(cx * cx + cy * cy) / (2.0 * center_sigma * center_sigma))

    s = np.clip(edge_weight * g + center_weight * center, 0.0, 1.0)
    s = np.power(s, gamma)
    w_auto = np.rint(w_min + (255 - w_min) * s)
    w = np.rint(255.0 * (1.0 - strength) + w_auto * strength)
    return np.clip(w, 1, 255).astype(np.int64).reshape(-1)


def load_weights(path: str, side: int) -> np.ndarray:
    """Load external weights: .npy flattened, or an image converted to L and resized."""
    src = Path(path)
    if src.suffix.lower() == ".npy":
        arr = np.asarray(np.load(src, allow_pickle=False)).reshape(-1)
        if arr.size != side * side:
            raise ValueError(f"weights size {arr.size} != {side * side}: {path}")
    else:
        with Image.open(src) as im:
            gray = im.convert("L").resize((side, side), Image.Resampling.LANCZOS)
            arr = np.asarray(gray, dtype=np.int64).reshape(-1)
    return np.clip(arr, 1, 255).astype(np.int64)
