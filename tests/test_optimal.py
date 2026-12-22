"""Day-6 acceptance 10.2: the optimal reference must be provably optimal."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ppm.mapping import cost, rank_assignment, swap_assignment
from ppm.optimal import MAX_SIDE, build_cost_matrix, optimal_assignment


def _pair(side: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return (
        rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8),
    )


def _brute_force_j(matrix: np.ndarray) -> int:
    n = matrix.shape[0]
    best = None
    for perm in itertools.permutations(range(n)):
        total = int(matrix[np.arange(n), perm].sum())
        if best is None or total < best:
            best = total
    assert best is not None
    return best


def test_matrix_matches_scalar_cost() -> None:
    side = 8
    source, target = _pair(side, seed=1)
    weights = np.random.default_rng(2).integers(1, 256, size=side * side, dtype=np.int64)
    matrix = build_cost_matrix(source, target, proximity=13, weights=weights)

    pos_x = np.tile(np.arange(side, dtype=np.int64), side)
    pos_y = np.repeat(np.arange(side, dtype=np.int64), side)
    src = source.reshape(-1, 3).astype(np.int64)
    tgt = target.reshape(-1, 3).astype(np.int64)

    rng = np.random.default_rng(3)
    for _ in range(200):
        t = int(rng.integers(0, side * side))
        s = int(rng.integers(0, side * side))
        expected = cost(
            t,
            s,
            pos_x,
            pos_y,
            src[:, 0],
            src[:, 1],
            src[:, 2],
            pos_x,
            pos_y,
            tgt[:, 0],
            tgt[:, 1],
            tgt[:, 2],
            weights,
            13,
        )
        assert int(matrix[t, s]) == int(expected), (t, s)


def test_matrix_dtype_and_shape() -> None:
    source, target = _pair(5, seed=1)
    matrix = build_cost_matrix(source, target)
    assert matrix.shape == (25, 25)
    assert matrix.dtype == np.int64


@pytest.mark.parametrize("seed", [0, 1])
def test_optimal_matches_brute_force_side2(seed: int) -> None:
    source, target = _pair(2, seed=seed)
    matrix = build_cost_matrix(source, target)
    a_opt, j_opt = optimal_assignment(source, target)

    assert sorted(a_opt.tolist()) == list(range(4))
    assert int(matrix[np.arange(4), a_opt].sum()) == j_opt
    assert j_opt == _brute_force_j(matrix)


@pytest.mark.parametrize("seed", [0, 1])
def test_optimal_matches_brute_force_side3(seed: int) -> None:
    source, target = _pair(3, seed=seed)
    matrix = build_cost_matrix(source, target)
    a_opt, j_opt = optimal_assignment(source, target)

    assert sorted(a_opt.tolist()) == list(range(9))
    assert j_opt == _brute_force_j(matrix)


def test_heuristic_is_not_better_than_optimal() -> None:
    side = 16
    source, target = _pair(side, seed=4)
    _, j_opt = optimal_assignment(source, target, proximity=13)

    for label, assignment in (
        ("rank", rank_assignment(source, target)),
        ("swap", swap_assignment(source, target, max_gen=40, seed=0, engine="py")),
    ):
        matrix = build_cost_matrix(source, target)
        j_heur = int(matrix[np.arange(side * side), np.asarray(assignment, dtype=np.int64)].sum())
        assert j_heur >= j_opt, f"{label} beat the exact solver: {j_heur} < {j_opt}"


def test_gate_rejects_large_grids() -> None:
    source, target = _pair(MAX_SIDE + 1, seed=5)
    with pytest.raises(ValueError):
        optimal_assignment(source, target)


def test_reproducible_solution_value() -> None:
    source, target = _pair(6, seed=6)
    a1, j1 = optimal_assignment(source, target, proximity=20)
    a2, j2 = optimal_assignment(source, target, proximity=20)

    assert np.array_equal(a1, a2)
    assert j1 == j2
