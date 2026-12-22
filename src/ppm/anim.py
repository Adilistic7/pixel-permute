"""Day-4 animations: process replay and fly-interpolation GIFs (doc 3.5-3.7).

Both renderers consume the frozen contracts only: ``source``, the per-generation
snapshots collected in ``on_gen`` (each an ``(n,) int32`` permutation), and the
final ``assignment``. Output is GIF + optional PNG frames via Pillow; no video
codecs, no new dependencies.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def upsample_nearest(img: np.ndarray, scale: int) -> np.ndarray:
    """(S, S, 3) -> (S*scale, S*scale, 3) by pixel replication (NEAREST)."""
    scale = int(scale)
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    if scale == 1:
        return np.ascontiguousarray(img, dtype=np.uint8)
    return np.repeat(np.repeat(np.asarray(img, dtype=np.uint8), scale, axis=0), scale, axis=1)


def _sample_indices(count: int, frames: int) -> np.ndarray:
    """Evenly spaced indices that always include the first and the last frame."""
    if count <= frames:
        return np.arange(count, dtype=np.int64)
    idx = np.rint(np.linspace(0, count - 1, frames)).astype(np.int64)
    return np.unique(idx)


def _write_gif(frames: list[Image.Image], path: Path, fps: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1, int(round(1000.0 / max(float(fps), 1e-3))))
    # disposal=2 replaces the whole frame, otherwise GIF playback ghosts.
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        disposal=2,
    )
    return path


def _save_frame(frame: np.ndarray, directory: Path | None, name: str) -> None:
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(directory / name)


def _splat_supersampled(
    fy: np.ndarray, fx: np.ndarray, colors: np.ndarray, side: int, ss: int
) -> np.ndarray:
    """Scatter pixels onto an ``ss``-times finer grid, then average each cell.

    Each pixel gets a deterministic sub-cell slot (index-derived), so collisions
    blend instead of "last write wins" and empty cells stay black. Because the
    assignment is a permutation, the first and last frames still land one pixel
    per cell and therefore round-trip exactly.
    """
    n = fy.size
    sub = np.arange(n, dtype=np.int64)
    hy = fy * ss + (sub // ss) % ss
    hx = fx * ss + sub % ss
    hi = np.zeros((side * ss, side * ss, 3), dtype=np.float64)
    count = np.zeros((side * ss, side * ss), dtype=np.float64)
    np.add.at(hi, (hy, hx), colors.astype(np.float64))
    np.add.at(count, (hy, hx), 1.0)

    block_sum = hi.reshape(side, ss, side, ss, 3).sum(axis=(1, 3))
    block_count = count.reshape(side, ss, side, ss).sum(axis=(1, 3))
    canvas = np.zeros((side, side, 3), dtype=np.float64)
    np.divide(block_sum, block_count[..., None], out=canvas, where=block_count[..., None] > 0)
    return np.rint(canvas).astype(np.uint8)


def process_frames(source: np.ndarray, snapshots, *, frames: int = 60) -> list[np.ndarray]:
    """Sampled, un-upscaled replay frames; always includes the first and last."""
    side = source.shape[0]
    n = side * side
    if not snapshots:
        raise ValueError("snapshots must contain at least the initial assignment")
    if frames < 2:
        raise ValueError(f"frames must be >= 2, got {frames}")

    colors = source.reshape(-1, 3)
    idx = _sample_indices(len(snapshots), int(frames))
    out: list[np.ndarray] = []
    for si in idx:
        snap = np.asarray(snapshots[int(si)])
        if snap.shape != (n,):
            raise ValueError(f"snapshot {int(si)} shape {snap.shape} != ({n},)")
        out.append(colors[snap].reshape(side, side, 3).copy())
    return out


def fly_frames(
    source: np.ndarray, assignment: np.ndarray, *, frames: int = 90, supersample: int = 1
) -> list[np.ndarray]:
    """Un-upscaled flight frames; frame 0 is the source, the last is the result."""
    side = source.shape[0]
    n = side * side
    a = np.asarray(assignment)
    if a.shape != (n,):
        raise ValueError(f"assignment shape {a.shape} != ({n},)")
    if frames < 2:
        raise ValueError(f"frames must be >= 2, got {frames}")
    ss = int(supersample)
    if ss < 1:
        raise ValueError(f"supersample must be >= 1, got {ss}")

    pos_x = np.tile(np.arange(side, dtype=np.int64), side)
    pos_y = np.repeat(np.arange(side, dtype=np.int64), side)
    inv = np.empty(n, dtype=np.int64)
    inv[a] = np.arange(n, dtype=np.int64)
    dest_x = pos_x[inv]
    dest_y = pos_y[inv]

    colors = source.reshape(-1, 3)
    out: list[np.ndarray] = []
    last = frames - 1

    for k in range(frames):
        t = k / last
        fx = np.rint((1.0 - t) * pos_x + t * dest_x).astype(np.int64)
        fy = np.rint((1.0 - t) * pos_y + t * dest_y).astype(np.int64)
        np.clip(fx, 0, side - 1, out=fx)
        np.clip(fy, 0, side - 1, out=fy)

        if ss == 1:
            canvas = np.zeros((side, side, 3), dtype=np.uint8)
            canvas[fy, fx] = colors  # later pixel wins; ascending index order
        else:
            canvas = _splat_supersampled(fy, fx, colors, side, ss)
        out.append(canvas)
    return out


def render_process_gif(
    source: np.ndarray,
    snapshots,
    path,
    *,
    frames: int = 60,
    fps: float = 12,
    scale: int = 4,
    keep_frames_dir=None,
) -> Path:
    """Replay the search generation by generation as a GIF (doc 3.5)."""
    keep = None if keep_frames_dir is None else Path(keep_frames_dir)
    out_frames: list[Image.Image] = []

    for k, img in enumerate(process_frames(source, snapshots, frames=frames)):
        up = upsample_nearest(img, scale)
        _save_frame(up, keep, f"process_{k:04d}.png")
        out_frames.append(Image.fromarray(up))

    return _write_gif(out_frames, Path(path), fps)


def render_fly_gif(
    source: np.ndarray,
    assignment: np.ndarray,
    path,
    *,
    frames: int = 90,
    fps: float = 20,
    scale: int = 4,
    supersample: int = 1,
    keep_frames_dir=None,
) -> Path:
    """Fly each pixel linearly from its origin to its final cell (doc 3.6)."""
    keep = None if keep_frames_dir is None else Path(keep_frames_dir)
    out_frames: list[Image.Image] = []

    for k, canvas in enumerate(fly_frames(source, assignment, frames=frames, supersample=supersample)):
        up = upsample_nearest(canvas, scale)
        _save_frame(up, keep, f"fly_{k:04d}.png")
        out_frames.append(Image.fromarray(up))

    return _write_gif(out_frames, Path(path), fps)
