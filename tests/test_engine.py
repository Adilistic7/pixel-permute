"""Day-4 acceptance: engine parity, reproducibility, snapshots, fallback (doc 8.1-8.4, 8.7)."""

from __future__ import annotations

import numpy as np
import pytest

from ppm import cli
from ppm.fast import _next_u64_nb, _next_u64_py, numba_available
from ppm.io import save_rgb
from ppm.mapping import swap_assignment

SIDE = 32

requires_numba = pytest.mark.skipif(not numba_available(), reason="numba is not installed")


def _pair(seed: int = 0, side: int = SIDE) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    source = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    target = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    return source, target


@requires_numba
def test_prng_streams_are_bit_identical() -> None:
    s_py = s_nb = 0
    for _ in range(1000):
        s_py, r_py = _next_u64_py(s_py)
        s_nb, r_nb = _next_u64_nb(np.uint64(s_nb))
        assert int(r_py) == int(r_nb)
    assert int(s_py) == int(s_nb)


@requires_numba
def test_engines_are_bit_identical_on_a_full_run() -> None:
    source, target = _pair(0)

    numba_trace: list[tuple[int, int]] = []
    py_trace: list[tuple[int, int]] = []
    a_nb = swap_assignment(
        source, target, seed=0, engine="numba", on_gen=lambda g, a, s: numba_trace.append((g, int(s)))
    )
    a_py = swap_assignment(
        source, target, seed=0, engine="py", on_gen=lambda g, a, s: py_trace.append((g, int(s)))
    )

    assert np.array_equal(a_nb, a_py)
    assert numba_trace == py_trace  # same generations, same per-generation swap counts


@pytest.mark.parametrize("engine", ["py", pytest.param("numba", marks=requires_numba)])
def test_same_engine_is_reproducible(engine: str) -> None:
    source, target = _pair(1)
    a1 = swap_assignment(source, target, seed=11, max_gen=10, engine=engine)
    a2 = swap_assignment(source, target, seed=11, max_gen=10, engine=engine)
    assert np.array_equal(a1, a2)


@pytest.mark.parametrize("engine", ["py", pytest.param("numba", marks=requires_numba)])
def test_snapshots_are_complete(engine: str) -> None:
    side = 16
    n = side * side
    source, target = _pair(2, side)
    snapshots = [np.arange(n, dtype=np.int32)]
    gens: list[int] = []

    def on_gen(gen: int, assignment: np.ndarray, swapped: int) -> None:
        gens.append(gen)
        snapshots.append(assignment.copy())

    final = swap_assignment(source, target, seed=0, max_gen=8, engine=engine, on_gen=on_gen)

    assert np.array_equal(snapshots[0], np.arange(n, dtype=np.int32))
    assert gens == list(range(1, len(gens) + 1))
    assert len(snapshots) == len(gens) + 1
    assert np.array_equal(snapshots[-1], final)
    for snap in snapshots:
        assert sorted(snap.tolist()) == list(range(n))


def test_unknown_engine_is_rejected() -> None:
    source, target = _pair(3)
    with pytest.raises(ValueError):
        swap_assignment(source, target, max_gen=1, engine="cuda")


def test_numba_engine_without_numba_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ppm.mapping.numba_available", lambda: False)
    source, target = _pair(4)
    with pytest.raises(RuntimeError, match="numba"):
        swap_assignment(source, target, max_gen=2, engine="numba")


def test_cli_numba_engine_without_numba_returns_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("ppm.cli.numba_available", lambda: False)
    rc = cli.main(["-s", "missing.jpg", "-t", "missing.jpg", "--engine", "numba"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "numba" in captured.err and "pip install" in captured.err


def test_cli_auto_engine_falls_back_and_warns(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    monkeypatch.setattr("ppm.cli.numba_available", lambda: False)
    rng = np.random.default_rng(5)
    src_path = tmp_path / "src.png"
    tgt_path = tmp_path / "tgt.png"
    save_rgb(rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8), str(src_path))
    save_rgb(rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8), str(tgt_path))

    rc = cli.main(
        [
            "-s",
            str(src_path),
            "-t",
            str(tgt_path),
            "--side",
            "8",
            "--engine",
            "auto",
            "--weights",
            "uniform",
            "--anim",
            "none",
            "--no-contact",
            "-o",
            str(tmp_path / "out.png"),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "falls back" in captured.err
    assert "engine=py" in captured.out
    assert (tmp_path / "out.png").exists()
