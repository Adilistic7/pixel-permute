"""Day-2 acceptance invariants for the swap search (doc sections 9.1-9.4).

Day-4: every swap test runs under both engines ("py" reference and "numba").
"""

from __future__ import annotations

import numpy as np
import pytest

from ppm.fast import numba_available
from ppm.mapping import (
    apply_assignment,
    cost,
    rank_assignment,
    swap_assignment,
    total_cost,
)
from ppm.metrics import displacement_stats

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


def test_cost_numeric_boundary_is_int64_safe() -> None:
    """P=13, d^2 = 127^2 + 127^2 = 32258 -> (13 * 32258)^2 > 1e11."""
    n = 128 * 128
    last = n - 1
    sx = [0] * n
    sy = [0] * n
    tx = [0] * n
    ty = [0] * n
    tx[last] = 127
    ty[last] = 127
    zeros = [0] * n
    w = [255] * n

    value = cost(last, 0, sx, sy, zeros, zeros, zeros, tx, ty, zeros, zeros, zeros, w, 13)
    assert isinstance(value, int)
    assert value == (13 * 32258) ** 2
    assert value > 1e11


@pytest.mark.parametrize("engine", ENGINES)
def test_swap_is_permutation_and_conserves_pixels(engine: str) -> None:
    source, target = _pair(seed=1)
    assignment = swap_assignment(source, target, max_gen=12, seed=0, engine=engine)
    n = SIDE * SIDE

    assert assignment.shape == (n,)
    assert assignment.dtype == np.int32
    assert sorted(assignment.tolist()) == list(range(n))

    out = apply_assignment(source, assignment)
    src_flat = source.reshape(-1, 3)
    out_flat = out.reshape(-1, 3)
    assert np.array_equal(np.sort(src_flat, axis=0), np.sort(out_flat, axis=0))


@pytest.mark.parametrize("engine", ENGINES)
def test_total_cost_is_non_increasing(engine: str) -> None:
    source, target = _pair(seed=2)
    costs: list[int] = []

    def on_gen(gen: int, assignment: np.ndarray, swapped: int) -> None:
        costs.append(total_cost(assignment, source, target, proximity=13))

    swap_assignment(source, target, max_gen=25, seed=0, engine=engine, on_gen=on_gen)

    assert len(costs) == 25
    assert all(costs[k + 1] <= costs[k] for k in range(len(costs) - 1)), costs


@pytest.mark.parametrize("engine", ENGINES)
def test_swap_is_reproducible(engine: str) -> None:
    source, target = _pair(seed=3)
    a1 = swap_assignment(source, target, max_gen=8, seed=7, engine=engine)
    a2 = swap_assignment(source, target, max_gen=8, seed=7, engine=engine)

    assert np.array_equal(a1, a2)


@pytest.mark.parametrize("engine", ENGINES)
def test_displacement_is_bounded(engine: str) -> None:
    source, target = _pair(seed=4)
    assignment = swap_assignment(source, target, max_gen=60, seed=0, engine=engine)
    rank = rank_assignment(source, target)

    swap_mean = displacement_stats(assignment, SIDE)["mean_disp"]
    rank_mean = displacement_stats(rank, SIDE)["mean_disp"]

    assert swap_mean < 0.25 * SIDE
    assert swap_mean < 0.5 * rank_mean
