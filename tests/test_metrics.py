"""Day-6 acceptance 10.1: metrics with known answers (doc §10.1)."""

from __future__ import annotations

import numpy as np
import pytest

from ppm import metrics
from ppm.mapping import apply_assignment, rank_assignment

SIDE = 32


def _pair(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    source = rng.integers(0, 256, size=(SIDE, SIDE, 3), dtype=np.uint8)
    target = rng.integers(0, 256, size=(SIDE, SIDE, 3), dtype=np.uint8)
    return source, target


def test_identity_assignment_is_the_source() -> None:
    source, target = _pair(1)
    identity = np.arange(SIDE * SIDE, dtype=np.int32)

    assert np.array_equal(apply_assignment(source, identity), source)

    stats = metrics.displacement_stats(identity, SIDE)
    assert stats["mean_disp"] == pytest.approx(0.0, abs=1e-12)
    assert stats["max_disp"] == pytest.approx(0.0, abs=1e-12)
    assert stats["mean_disp_norm"] == pytest.approx(0.0, abs=1e-12)

    band = metrics.dual_band(source, target, source)
    assert band["high_retain"] == pytest.approx(1.0, abs=1e-9)


def test_result_equal_to_target_matches_low_frequency() -> None:
    source, target = _pair(2)
    identity = np.arange(SIDE * SIDE, dtype=np.int32)

    band = metrics.dual_band(source, target, target)
    assert band["low_align"] == pytest.approx(1.0, abs=1e-9)
    assert band["psnr"] == float("inf")

    record = metrics.evaluate(source, target, identity, weights=None, proximity=13)
    assert record["psnr"] == float("inf") or record["psnr"] < 100.0


def test_random_permutation_displacement_bounds() -> None:
    rng = np.random.default_rng(7)
    assignment = rng.permutation(SIDE * SIDE).astype(np.int32)

    stats = metrics.displacement_stats(assignment, SIDE)
    # doc §10.1 says mean_disp <= 0.5·side, but a uniform random permutation on a
    # square grid averages ~0.527·side (corner cells are far more likely), so the
    # measured bound is 0.6·side; the inequality below is still a real sanity check.
    assert 0.0 <= stats["mean_disp"] <= 0.6 * SIDE
    assert stats["disp_p95"] >= stats["mean_disp"]
    assert stats["max_disp"] >= stats["disp_p95"] >= stats["mean_disp"]
    assert stats["mean_disp_norm"] == pytest.approx(stats["mean_disp"] / SIDE, abs=1e-12)


def test_rank_mapping_displacement_is_large() -> None:
    source, target = _pair(3)
    rank = rank_assignment(source, target)
    stats = metrics.displacement_stats(rank, SIDE)
    assert stats["mean_disp"] > 0.5 * SIDE
    assert sorted(rank.tolist()) == list(range(SIDE * SIDE))


def test_uniform_weights_region_stats() -> None:
    source, target = _pair(4)
    assignment = rank_assignment(source, target)
    result = apply_assignment(source, assignment)
    weights = np.full(SIDE * SIDE, 255, dtype=np.int64)

    band = metrics.dual_band(source, target, result)
    region = metrics.weight_region_stats(source, target, result, weights, SIDE, assignment=assignment)

    assert region["frac_w_ge200"] == pytest.approx(1.0, abs=1e-12)
    assert region["low_align_hi"] == pytest.approx(band["low_align"], abs=1e-9)
    assert region["high_retain_lo"] is None  # lo = w < 100 is empty
    assert region["mean_disp_hi"] is not None


def test_region_stats_are_none_without_weights() -> None:
    source, target = _pair(5)
    assignment = rank_assignment(source, target)
    record = metrics.evaluate(source, target, assignment)

    assert record["frac_w_ge200"] is None
    assert record["low_align_hi"] is None
    assert record["high_retain_lo"] is None
    assert record["mean_disp_hi"] is None
    assert record["total_cost"] > 0


def test_gaussian_blur_preserves_constants() -> None:
    const = np.full((SIDE, SIDE), 123.5, dtype=np.float64)
    blurred = metrics.gaussian_blur(const, metrics.sigma_low(SIDE))
    assert np.allclose(blurred, const, atol=1e-9)

    small = np.full((7, 5), 9.0, dtype=np.float64)
    assert np.allclose(metrics.gaussian_blur(small, 2.0), small, atol=1e-9)


def test_gaussian_kernel_sums_to_one() -> None:
    for sigma in (1.0, 2.0, 4.0, 8.0):
        k = metrics.gaussian_kernel(sigma)
        assert k.sum() == pytest.approx(1.0, abs=1e-12)
        assert k.size == 2 * int(np.ceil(3.0 * sigma)) + 1
        assert np.allclose(k, k[::-1], atol=0.0)  # symmetric


def test_sigma_low_scale() -> None:
    assert metrics.sigma_low(128) == pytest.approx(8.0)
    assert metrics.sigma_low(64) == pytest.approx(4.0)
    assert metrics.sigma_low(32) == pytest.approx(2.0)
    assert metrics.sigma_low(8) == pytest.approx(1.0)


def test_luma_matches_rec601() -> None:
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    img[:, :, 0] = 255
    assert np.allclose(metrics.luma(img), 0.299 * 255.0)

    img[:] = 0
    img[:, :, 1] = 255
    assert np.allclose(metrics.luma(img), 0.587 * 255.0)

    img[:] = 0
    img[:, :, 2] = 255
    assert np.allclose(metrics.luma(img), 0.114 * 255.0)


def test_pearson_degenerate_is_zero() -> None:
    flat = np.zeros(16, dtype=np.float64)
    ramp = np.arange(16, dtype=np.float64)
    assert metrics.pearson(flat, ramp) == 0.0
    assert metrics.pearson(ramp, ramp) == pytest.approx(1.0, abs=1e-12)
    assert metrics.pearson(ramp, -ramp) == pytest.approx(-1.0, abs=1e-12)


def test_evaluate_keys_are_stable() -> None:
    source, target = _pair(6)
    weights = np.full(SIDE * SIDE, 180, dtype=np.int64)
    record = metrics.evaluate(source, target, rank_assignment(source, target), weights=weights)

    expected = {
        "total_cost",
        "low_align",
        "high_retain",
        "psnr",
        "mean_disp",
        "max_disp",
        "disp_p95",
        "mean_disp_norm",
        "frac_w_ge200",
        "low_align_hi",
        "high_retain_lo",
        "mean_disp_hi",
    }
    assert set(record) == expected
    assert isinstance(record["total_cost"], int)


def test_shape_validation() -> None:
    source, target = _pair(8)
    with pytest.raises(ValueError):
        metrics.evaluate(source, target[:16], np.arange(SIDE * SIDE, dtype=np.int32))
    with pytest.raises(ValueError):
        metrics.displacement_stats(np.arange(5, dtype=np.int32), SIDE)
    with pytest.raises(ValueError):
        metrics.luma(np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        metrics.gaussian_kernel(0.0)
