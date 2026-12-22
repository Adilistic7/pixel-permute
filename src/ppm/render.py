"""Rendering helpers: assignment playback and optional intermediate frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import save_rgb
from .mapping import apply_assignment


def render(source: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    """Materialize the permuted image."""
    return apply_assignment(source, assignment)


def render_frames(
    source: np.ndarray, assignment: np.ndarray, out_dir: str, n_frames: int = 12
) -> list[str]:
    """Write frames where each pixel moves linearly from its origin to its target cell."""
    side = source.shape[0]
    n = side * side
    assignment = np.asarray(assignment)

    ys, xs = np.mgrid[0:side, 0:side]
    src_y = ys.reshape(-1).astype(np.float64)
    src_x = xs.reshape(-1).astype(np.float64)

    tgt_flat = np.empty(n, dtype=np.int64)
    tgt_flat[assignment] = np.arange(n, dtype=np.int64)
    tgt_y = (tgt_flat // side).astype(np.float64)
    tgt_x = (tgt_flat % side).astype(np.float64)

    colors = source.reshape(-1, 3)
    out_path = Path(out_dir)
    written: list[str] = []

    for i in range(n_frames):
        t = i / (n_frames - 1)
        py = np.rint((1.0 - t) * src_y + t * tgt_y).astype(np.int64)
        px = np.rint((1.0 - t) * src_x + t * tgt_x).astype(np.int64)
        np.clip(py, 0, side - 1, out=py)
        np.clip(px, 0, side - 1, out=px)

        frame = np.zeros_like(source)
        frame[py, px] = colors

        path = out_path / f"frame_{i:02d}.png"
        save_rgb(frame, str(path))
        written.append(str(path))

    return written
