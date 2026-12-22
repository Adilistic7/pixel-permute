"""Color math. Luminance uses Rec.601 exclusively."""

from __future__ import annotations

import numpy as np


def luminance(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (H, W) float64, Rec.601: 0.299R + 0.587G + 0.114B."""
    rgb = img.astype(np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def rgb_distance_sq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared RGB distance, broadcasting over trailing 3 axes."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    return np.sum(diff * diff, axis=-1)
