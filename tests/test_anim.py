"""Day-4 acceptance for the two animations (doc 8.5).

Frames are read back from the GIF. GIF is a 256-colour format, so the test
source uses only four colours: Pillow's palette then holds every colour exactly
and the round-trip is lossless. The PNG frame dump is checked separately for
bit-exact endpoints.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageSequence

from ppm.anim import render_fly_gif, render_process_gif, upsample_nearest
from ppm.io import load_rgb
from ppm.mapping import apply_assignment, swap_assignment

SIDE = 16
SCALE = 2
PALETTE = np.array([[10, 20, 30], [200, 40, 90], [255, 255, 255], [0, 0, 0]], dtype=np.uint8)


def _source() -> np.ndarray:
    idx = np.arange(SIDE * SIDE).reshape(SIDE, SIDE) % 4
    return PALETTE[idx]


def _target() -> np.ndarray:
    idx = (np.arange(SIDE * SIDE).reshape(SIDE, SIDE) // 3) % 4
    return PALETTE[idx]


def _read_frames(path) -> list[np.ndarray]:
    with Image.open(path) as im:
        return [np.asarray(frame.convert("RGB")).copy() for frame in ImageSequence.Iterator(im)]


def _downsample(img: np.ndarray, scale: int) -> np.ndarray:
    h, w = img.shape[0] // scale, img.shape[1] // scale
    return img.reshape(h, scale, w, scale, 3).mean(axis=(1, 3)).round().astype(np.uint8)


def test_upsample_nearest_replicates_pixels() -> None:
    img = _source()
    up = upsample_nearest(img, 3)
    assert up.shape == (SIDE * 3, SIDE * 3, 3)
    assert np.array_equal(up[:, :, :], np.repeat(np.repeat(img, 3, axis=0), 3, axis=1))
    assert np.array_equal(up[0:3, 0:3], np.broadcast_to(img[0, 0], (3, 3, 3)))


def test_fly_gif_endpoints(tmp_path) -> None:
    source = _source()
    target = _target()
    assignment = swap_assignment(source, target, seed=0, max_gen=4)

    path = render_fly_gif(source, assignment, tmp_path / "fly.gif", frames=6, fps=20, scale=SCALE)
    frames = _read_frames(path)

    assert len(frames) == 6
    assert frames[0].shape == (SIDE * SCALE, SIDE * SCALE, 3)
    assert np.array_equal(_downsample(frames[0], SCALE), source)
    assert np.array_equal(_downsample(frames[-1], SCALE), apply_assignment(source, assignment))


def test_fly_png_frames_are_bit_exact(tmp_path) -> None:
    source = _source()
    target = _target()
    assignment = swap_assignment(source, target, seed=0, max_gen=4)
    frames_dir = tmp_path / "frames"

    render_fly_gif(
        source,
        assignment,
        tmp_path / "fly.gif",
        frames=5,
        fps=20,
        scale=SCALE,
        keep_frames_dir=frames_dir,
    )
    names = sorted(p.name for p in frames_dir.iterdir())
    assert names == [f"fly_{k:04d}.png" for k in range(5)]

    first = load_rgb(str(frames_dir / "fly_0000.png"))
    last = load_rgb(str(frames_dir / "fly_0004.png"))
    assert np.array_equal(_downsample(first, SCALE), source)
    assert np.array_equal(_downsample(last, SCALE), apply_assignment(source, assignment))


def test_process_gif_endpoints(tmp_path) -> None:
    source = _source()
    target = _target()
    snapshots = [np.arange(SIDE * SIDE, dtype=np.int32)]

    def on_gen(gen: int, assignment: np.ndarray, swapped: int) -> None:
        snapshots.append(assignment.copy())

    final = swap_assignment(source, target, seed=0, max_gen=5, on_gen=on_gen)

    path = render_process_gif(source, snapshots, tmp_path / "process.gif", frames=4, fps=12, scale=SCALE)
    frames = _read_frames(path)

    assert len(frames) == 4
    assert frames[0].shape == (SIDE * SCALE, SIDE * SCALE, 3)
    assert np.array_equal(_downsample(frames[0], SCALE), source)
    assert np.array_equal(_downsample(frames[-1], SCALE), apply_assignment(source, final))


def test_fly_supersample_keeps_endpoints(tmp_path) -> None:
    source = _source()
    assignment = swap_assignment(source, _target(), seed=0, max_gen=3)

    path = render_fly_gif(
        source, assignment, tmp_path / "fly_ss.gif", frames=4, fps=20, scale=1, supersample=2
    )
    frames = _read_frames(path)

    assert np.array_equal(frames[0], source)
    assert np.array_equal(frames[-1], apply_assignment(source, assignment))
