"""Day-3 acceptance invariants for automatic weights (doc sections 9.1-9.6).

Day-4: swap runs are parameterised over both engines.
"""

from __future__ import annotations

import numpy as np
import pytest

from ppm.fast import numba_available
from ppm.mapping import apply_assignment, cost, swap_assignment, total_cost
from ppm.weights import build_weights

SIDE = 32

ENGINES = [
    "py",
    pytest.param("numba", marks=pytest.mark.skipif(not numba_available(), reason="numba is not installed")),
]


def _pair(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    source = rng.integers(0, 256, size=(SIDE, SIDE, 3), dtype=np.uint8)
    target = rng.integers(0, 256, size=(SIDE, SIDE, 3), dtype=np.uint8)
    return source, target


def test_weights_shape_type_range_and_determinism() -> None:
    _, target = _pair(0)
    w = build_weights(target)

    assert w.shape == (SIDE * SIDE,)
    assert w.dtype == np.int64
    assert 1 <= w.min() and w.max() <= 255
    assert np.array_equal(w, build_weights(target))


@pytest.mark.parametrize("engine", ENGINES)
def test_strength_zero_is_uniform_and_matches_day2(engine: str) -> None:
    source, target = _pair(1)
    w0 = build_weights(target, strength=0.0)
    assert np.all(w0 == 255)

    baseline = swap_assignment(source, target, seed=0, max_gen=6, engine=engine)
    explicit = swap_assignment(source, target, seed=0, max_gen=6, engine=engine, weights=w0)
    assert np.array_equal(baseline, explicit)


def test_weight_scales_color_term() -> None:
    n = 4
    zeros = [0] * n
    tx = [0] * n
    ty = [0] * n
    tr = [10] * n
    tg = [20] * n
    tb = [30] * n
    w_hi = [255] * n
    w_lo = [100] * n

    c_hi = cost(0, 0, zeros, zeros, zeros, zeros, zeros, tx, ty, tr, tg, tb, w_hi, 13)
    c_lo = cost(0, 0, zeros, zeros, zeros, zeros, zeros, tx, ty, tr, tg, tb, w_lo, 13)
    delta_rgb = 10 * 10 + 20 * 20 + 30 * 30

    assert c_hi - c_lo == (255 - 100) * delta_rgb


def test_synthetic_disk_directionality() -> None:
    side = 128
    yy, xx = np.mgrid[0:side, 0:side]
    disk = (xx - 63.5) ** 2 + (yy - 63.5) ** 2 <= 30**2
    target = np.zeros((side, side, 3), dtype=np.uint8)
    target[disk] = 255

    w = build_weights(target).reshape(side, side)

    assert w[63, 63] > w[0, 0]
    assert w[63, 95] > w[0, 0]
    assert w.min() >= 1 and w.max() <= 255


@pytest.mark.parametrize("engine", ENGINES)
def test_auto_weights_change_assignment_and_stay_monotone(engine: str) -> None:
    source, target = _pair(2)
    w = build_weights(target, strength=0.8)

    uniform = swap_assignment(source, target, seed=0, max_gen=12, engine=engine)
    weighted = swap_assignment(source, target, seed=0, max_gen=12, engine=engine, weights=w)
    assert not np.array_equal(uniform, weighted)

    costs: list[int] = []

    def on_gen(gen: int, assignment: np.ndarray, swapped: int) -> None:
        costs.append(total_cost(assignment, source, target, weights=w))

    swap_assignment(source, target, seed=0, max_gen=12, engine=engine, weights=w, on_gen=on_gen)
    assert all(costs[k + 1] <= costs[k] for k in range(len(costs) - 1)), costs


@pytest.mark.parametrize("engine", ENGINES)
def test_auto_weights_keep_day2_invariants(engine: str) -> None:
    source, target = _pair(3)
    w = build_weights(target)
    n = SIDE * SIDE

    assignment = swap_assignment(source, target, seed=5, max_gen=10, engine=engine, weights=w)
    assert sorted(assignment.tolist()) == list(range(n))

    out = apply_assignment(source, assignment)
    src_flat = source.reshape(-1, 3)
    out_flat = out.reshape(-1, 3)
    assert np.array_equal(np.sort(src_flat, axis=0), np.sort(out_flat, axis=0))

    again = swap_assignment(source, target, seed=5, max_gen=10, engine=engine, weights=w)
    assert np.array_equal(assignment, again)


@pytest.mark.parametrize("engine", ENGINES)
def test_out_of_range_weights_are_rejected(engine: str) -> None:
    source, target = _pair(4)
    bad = np.full(SIDE * SIDE, 300, dtype=np.int64)
    with pytest.raises(ValueError):
        swap_assignment(source, target, max_gen=1, weights=bad, engine=engine)
