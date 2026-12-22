"""Image boundary: the only module that talks to PIL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: str) -> np.ndarray:
    """Load an image as (H, W, 3) uint8 RGB. EXIF orientation is ignored, alpha dropped."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def crop_square(img: np.ndarray, x: float = 0.0, y: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """Crop a square of side min(H, W) / scale.

    x / y in [-1, 1]: -1 = full left/top, 0 = center, 1 = full right/bottom.
    scale >= 1: larger values zoom in (smaller crop).
    """
    h, w = img.shape[:2]
    scale = max(1.0, float(scale))
    x = min(1.0, max(-1.0, float(x)))
    y = min(1.0, max(-1.0, float(y)))

    side = int(round(min(h, w) / scale))
    side = max(1, min(side, min(h, w)))

    left = int(round((w - side) * (1.0 + x) / 2.0))
    top = int(round((h - side) * (1.0 + y) / 2.0))
    left = min(max(0, left), w - side)
    top = min(max(0, top), h - side)

    return img[top : top + side, left : left + side]


def resize(img: np.ndarray, side: int) -> np.ndarray:
    """Resize to (side, side, 3) uint8 with PIL LANCZOS."""
    if img.shape[0] == side and img.shape[1] == side:
        return img.copy()
    out = Image.fromarray(img).resize((side, side), Image.Resampling.LANCZOS)
    return np.asarray(out, dtype=np.uint8).copy()


def save_rgb(img: np.ndarray, path: str) -> None:
    """Save (H, W, 3) uint8 RGB to path, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(target)


def make_contact_sheet(
    source: np.ndarray, target: np.ndarray, result: np.ndarray, path: str, gap: int = 8
) -> None:
    """Write source | target | result side by side, separated by white gaps."""
    panels = [source, target, result]
    height = max(p.shape[0] for p in panels)
    width = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    sheet = np.full((height, width, 3), 255, dtype=np.uint8)

    x = 0
    for panel in panels:
        sheet[: panel.shape[0], x : x + panel.shape[1]] = panel
        x += panel.shape[1] + gap

    save_rgb(sheet, path)
