"""Acceptance invariants for the Day-1 rank mapping (doc sections 9.1-9.4)."""

from __future__ import annotations

import numpy as np

from ppm.color import luminance
from ppm.mapping import apply_assignment, rank_assignment


def _pair(seed: int = 0, side: int = 64) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    source = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    target = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    return source, target


def test_assignment_is_permutation() -> None:
    source, target = _pair()
    assignment = rank_assignment(source, target)
    n = source.shape[0] ** 2

    assert assignment.shape == (n,)
    assert assignment.dtype == np.int32
    assert sorted(assignment.tolist()) == list(range(n))


def test_pixel_multiset_is_conserved() -> None:
    source, target = _pair(seed=1)
    out = apply_assignment(source, rank_assignment(source, target))

    src_flat = source.reshape(-1, 3)
    out_flat = out.reshape(-1, 3)
    assert out.shape == source.shape
    assert out.dtype == np.uint8
    assert np.array_equal(np.sort(src_flat, axis=0), np.sort(out_flat, axis=0))


def test_structure_aligns_with_target() -> None:
    source, target = _pair(seed=2, side=128)
    out = apply_assignment(source, rank_assignment(source, target))

    corr = np.corrcoef(luminance(out).ravel(), luminance(target).ravel())[0, 1]
    assert corr > 0.90, f"luminance correlation too low: {corr:.4f}"


def test_identical_images_round_trip_exactly() -> None:
    source, _ = _pair(seed=3)
    target = source.copy()
    out = apply_assignment(source, rank_assignment(source, target))

    assert np.array_equal(out, source)
