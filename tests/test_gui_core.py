"""Day-5 acceptance: GUI/CLI parity, layering rules, nogil, cancel, exports (doc 10.1-10.7)."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from ppm import anim, io
from ppm.fast import numba_available
from ppm.gui.main_window import CANCELLED, DONE, MainWindow
from ppm.gui.worker import SearchWorker
from ppm.mapping import apply_assignment, cost, swap_assignment, total_cost

GUI_DIR = Path(__file__).resolve().parents[1] / "src" / "ppm" / "gui"
SIDE = 32


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def _raw(seed: int = 0, side: int = SIDE) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw_src = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    raw_tgt = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    return raw_src, raw_tgt


def _palette_image(side: int = 16) -> np.ndarray:
    palette = np.array([[10, 20, 30], [200, 40, 90], [255, 255, 255], [0, 0, 0]], dtype=np.uint8)
    return palette[np.arange(side * side).reshape(side, side) % 4]


def _worker_params(side: int) -> dict:
    return {
        "side": side,
        "proximity": 13,
        "weights_mode": "uniform",
        "weight_strength": 0.8,
        "weight_min": 64,
        "seed": 0,
        "engine": "numba" if numba_available() else "py",
        "source_crop": [0.0, 0.0, 1.0],
        "target_crop": [0.0, 0.0, 1.0],
        "max_snapshots": 1000,
        "preview_stride": 4,
        "source_path": "memory://source",
        "target_path": "memory://target",
        "out_dir": "out",
    }


@pytest.mark.parametrize("engine", ["numba", "py"])
def test_gui_matches_cli_bit_for_bit(qapp, engine: str) -> None:
    """10.1: same parameters in GUI and CLI must give the same assignment."""
    if engine == "numba" and not numba_available():
        pytest.skip("numba is not installed")
    raw_src, raw_tgt = _raw(0)

    win = MainWindow()
    win.set_raw(raw_src, raw_tgt)
    win.set_params(side=SIDE, proximity=13, weights_mode="uniform", seed=0, engine=engine)
    meta = win.run_sync()

    a_cli = swap_assignment(raw_src, raw_tgt, proximity=13, weights=None, seed=0, engine=engine)
    assert np.array_equal(win.result_assignment, a_cli)

    gens: list[int] = []
    swap_assignment(
        raw_src,
        raw_tgt,
        proximity=13,
        seed=0,
        engine=engine,
        on_gen=lambda g, a, s: gens.append(int(g)),
    )
    assert meta["gens"] == len(gens)
    assert meta["side"] == SIDE
    assert meta["final_cost"] > 0
    assert win._state == DONE
    win.close()


def test_total_cost_matches_scalar_sum() -> None:
    """10.1: the vectorised total equals the sum of the scalar per-cell values."""
    for side in (32, 64):
        raw_src, raw_tgt = _raw(1, side)
        src = raw_src.astype(np.int64).reshape(-1, 3)
        tgt = raw_tgt.astype(np.int64).reshape(-1, 3)
        pos_x = np.tile(np.arange(side, dtype=np.int64), side).tolist()
        pos_y = np.repeat(np.arange(side, dtype=np.int64), side).tolist()
        sr, sg, sb = src[:, 0].tolist(), src[:, 1].tolist(), src[:, 2].tolist()
        tr, tg, tb = tgt[:, 0].tolist(), tgt[:, 1].tolist(), tgt[:, 2].tolist()
        w = [255] * (side * side)

        rng = np.random.default_rng(7)
        for _ in range(5):
            assignment = rng.permutation(side * side).astype(np.int32)
            expected = 0
            for t in range(side * side):
                expected += cost(
                    t, int(assignment[t]), pos_x, pos_y, sr, sg, sb, pos_x, pos_y, tr, tg, tb, w, 13
                )
            assert total_cost(assignment, raw_src, raw_tgt, proximity=13) == expected


def test_gui_layer_keeps_algorithms_out() -> None:
    """10.2: grep-style rules for the GUI package."""
    forbidden = (
        r"0\.99",
        r"splitmix",
        r"default_rng",
        r"np\.random",
        r"0x9E3779B9",
        r"(?<![\w.])cost\s*\(",
    )
    files = sorted(GUI_DIR.glob("*.py"))
    assert files, "gui package not found"
    for path in files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip().startswith("#"):
                continue
            for pattern in forbidden:
                assert re.search(pattern, line) is None, f"{path.name}:{lineno}: {pattern} -> {line}"
            if path.name != "worker.py":
                assert "swap_assignment(" not in line, f"{path.name}:{lineno}: must live in worker.py"


@pytest.mark.skipif(not numba_available(), reason="numba is not installed")
def test_nogil_keeps_main_thread_scheduled(qapp) -> None:
    """10.3: the kernel must release the GIL while it runs."""
    src, tgt = _raw(2, 128)
    counter = 0
    done = threading.Event()

    def tick() -> None:
        nonlocal counter
        while not done.is_set():
            counter += 1
            time.sleep(0.01)

    thread = threading.Thread(target=tick)
    thread.start()
    try:
        swap_assignment(src, tgt, engine="numba", max_gen=150)
    finally:
        done.set()
        thread.join()

    assert counter > 30, f"main thread was starved (counter={counter}); nogil missing?"


@pytest.mark.skipif(not numba_available(), reason="numba is not installed")
def test_worker_cancel_returns_partial_permutation(qapp) -> None:
    """10.4: cancel arrives within a second and leaves a valid partial permutation."""
    side = 128
    src, tgt = _raw(3, side)
    n = side * side
    worker = SearchWorker(src, tgt, np.full(n, 255, dtype=np.int64), _worker_params(side))

    got: dict = {}
    worker.cancelled.connect(lambda a, meta: got.update(assignment=a, meta=meta))
    worker.done.connect(lambda a, snaps, meta: got.update(assignment=a, meta=meta, done=True))
    worker.start()

    start = time.perf_counter()
    while time.perf_counter() - start < 0.1 and "assignment" not in got:
        qapp.processEvents()
        time.sleep(0.005)
    worker.cancel()

    deadline = time.perf_counter() + 1.0
    while "assignment" not in got and time.perf_counter() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    worker.wait(3000)

    assert "assignment" in got, "no partial result within 1 s of cancel"
    partial = got["assignment"]
    assert sorted(partial.tolist()) == list(range(n))
    if not got.get("done"):
        assert got["meta"]["cancelled"] is True


def test_frame_extractors_follow_day4_rules() -> None:
    """10.5: the extracted frame generators match the Day-4 sampling rules."""
    side = 16
    source = _palette_image(side)
    target = _palette_image(side)[::-1].copy()

    snapshots = [np.arange(side * side, dtype=np.int32)]
    assignment = swap_assignment(
        source,
        target,
        seed=0,
        max_gen=4,
        on_gen=lambda g, arr, s: snapshots.append(arr.copy()),
    )

    frames = anim.process_frames(source, snapshots, frames=3)
    assert len(frames) == 3
    assert all(frame.shape == (side, side, 3) and frame.dtype == np.uint8 for frame in frames)
    assert np.array_equal(frames[0], source)
    assert np.array_equal(frames[-1], apply_assignment(source, snapshots[-1]))

    all_frames = anim.process_frames(source, snapshots, frames=100)
    assert len(all_frames) == len(snapshots)

    fly = anim.fly_frames(source, assignment, frames=5)
    assert len(fly) == 5
    assert np.array_equal(fly[0], source)
    assert np.array_equal(fly[-1], apply_assignment(source, assignment))


def test_exports_write_all_artifacts(qapp, tmp_path) -> None:
    """10.6: PNG (1x and 4x), both GIFs and run.json are written."""
    raw_src, raw_tgt = _raw(4)
    win = MainWindow()
    win.set_raw(raw_src, raw_tgt)
    win.set_params(side=SIDE, weights_mode="uniform", seed=0, engine="numba")
    meta = win.run_sync()
    assert win._state == DONE

    png = win.export_result(tmp_path / "result.png")
    png_x4 = win.export_result(tmp_path / "result_x4.png", upscale=True)
    process_gif = win.export_process_gif(tmp_path / "process.gif", frames=8, fps=12, scale=1)
    fly_gif = win.export_fly_gif(tmp_path / "fly.gif", frames=8, fps=20, scale=1)
    meta_path = win.export_run_json(tmp_path / "run.json")

    for path in (png, png_x4, process_gif, fly_gif, meta_path):
        assert path.exists() and path.stat().st_size > 0

    assert io.load_rgb(str(png)).shape == (SIDE, SIDE, 3)
    assert io.load_rgb(str(png_x4)).shape == (SIDE * 4, SIDE * 4, 3)

    expected = apply_assignment(raw_src, win.result_assignment)
    assert np.array_equal(win.result, expected)
    assert np.array_equal(io.load_rgb(str(png)), expected)

    record = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in (
        "side",
        "proximity",
        "weights_mode",
        "weight_strength",
        "weight_min",
        "seed",
        "engine",
        "source_crop",
        "target_crop",
        "gens",
        "elapsed_s",
        "final_cost",
        "mean_displacement",
        "frac_w_ge_200",
        "source_path",
        "target_path",
        "out_dir",
    ):
        assert key in record, key
    assert record["gens"] == meta["gens"]
    win.close()


def test_export_refuses_incomplete_run(qapp) -> None:
    """10.6 / 3.6: after a cancel the GIF exports are refused, PNG stays available."""
    win = MainWindow()
    win.set_raw(*_raw(5, 16))
    win.set_params(side=16, weights_mode="uniform", seed=0, engine="py")
    win.run_sync()
    win._complete = False
    with pytest.raises(ValueError):
        win.export_process_gif("unused.gif")
    with pytest.raises(ValueError):
        win.export_fly_gif("unused.gif")
    win._set_state(CANCELLED)
    assert win.export_png_button.isEnabled()
    assert not win.export_gif_button.isEnabled()
    win.close()


def test_window_closes_cleanly(qapp) -> None:
    """10.7: a headless window can be built, used and closed."""
    win = MainWindow()
    win.set_raw(*_raw(6, 8))
    win.set_params(side=8, weights_mode="uniform", seed=0, engine="py")
    win.run_sync()
    assert win._state == DONE
    assert win.close() is True
    qapp.processEvents()
