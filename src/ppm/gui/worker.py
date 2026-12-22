"""Background search thread (Day-5 doc 3.2).

This module is the only place in ``ppm.gui`` allowed to call ``swap_assignment``.
Everything else lives in the library layer.
"""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QThread, Signal

from ..mapping import max_dist_at
from ..mapping import swap_assignment
from ..metrics import evaluate


class SearchCancelled(Exception):
    """Only used to abort ``swap_assignment`` from the ``on_gen`` callback."""


def build_meta(*, src, tgt, a, w, p, gens, elapsed) -> dict:
    """Flat run record for ``run.json`` (statistics only, no algorithm)."""
    a32 = np.asarray(a, dtype=np.int32)
    values = evaluate(src, tgt, a32, weights=w, proximity=int(p["proximity"]))
    return {
        "side": int(src.shape[0]),
        "proximity": int(p["proximity"]),
        "weights_mode": p["weights_mode"],
        "weight_strength": float(p["weight_strength"]),
        "weight_min": int(p["weight_min"]),
        "seed": int(p["seed"]),
        "engine": p["engine"],
        "source_crop": [float(v) for v in p["source_crop"]],
        "target_crop": [float(v) for v in p["target_crop"]],
        "gens": int(gens),
        "elapsed_s": round(float(elapsed), 3),
        "final_cost": int(values["total_cost"]),
        "mean_displacement": round(float(values["mean_disp"]), 3),
        "frac_w_ge_200": round(float(values["frac_w_ge200"]), 3),
        "source_path": p.get("source_path", ""),
        "target_path": p.get("target_path", ""),
        "out_dir": p.get("out_dir", ""),
    }


class SearchWorker(QThread):
    """Runs one swap search with snapshots, throttled previews and cancellation."""

    progressed = Signal(int, int, int, float)  # gen, max_dist, swapped, elapsed_s
    preview = Signal(object)  # (side, side, 3) uint8, already copied
    done = Signal(object, object, dict)  # assignment, snapshots, meta
    cancelled = Signal(object, dict)  # partial assignment, meta
    failed = Signal(str)

    def __init__(self, src, tgt, weights, params: dict, parent=None) -> None:
        super().__init__(parent)
        self.src = src
        self.tgt = tgt
        self.w = weights
        self.p = dict(params)
        self._abort = False
        self._last_a = None

    def cancel(self) -> None:
        """Ask the search to stop; takes effect between generations."""
        self._abort = True

    def run(self) -> None:  # noqa: D401 - Qt entry point
        p = self.p
        side = int(p["side"])
        n = side * side
        t0 = time.perf_counter()
        snaps = [np.arange(n, dtype=np.int32)]  # gen 0: the initial permutation
        state = {"gen": 0}
        stride = max(1, int(p.get("preview_stride", 4)))
        max_snaps = int(p.get("max_snapshots", 1000))

        def on_gen(gen: int, arr: np.ndarray, swapped: int) -> None:
            self._last_a = arr  # live buffer: the partial result if we cancel
            state["gen"] = gen
            if self._abort:
                raise SearchCancelled()
            if len(snaps) < max_snaps:
                snaps.append(arr.copy())
            if gen % stride == 0:
                img = self.src.reshape(-1, 3)[arr].reshape(side, side, 3).copy()
                self.preview.emit(img)
                self.progressed.emit(
                    gen, int(max_dist_at(side, gen)), int(swapped), time.perf_counter() - t0
                )

        try:
            a = swap_assignment(
                self.src,
                self.tgt,
                proximity=int(p["proximity"]),
                weights=self.w,
                seed=int(p["seed"]),
                engine=p["engine"],
                on_gen=on_gen,
            )
        except SearchCancelled:
            partial = (
                self._last_a.copy() if self._last_a is not None else np.arange(n, dtype=np.int32)
            )
            meta = build_meta(
                src=self.src,
                tgt=self.tgt,
                a=partial,
                w=self.w,
                p=p,
                gens=state["gen"],
                elapsed=time.perf_counter() - t0,
            )
            meta["cancelled"] = True
            self.cancelled.emit(partial, meta)
            return
        except Exception as exc:  # noqa: BLE001 - any failure becomes a UI message
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return

        meta = build_meta(
            src=self.src,
            tgt=self.tgt,
            a=a,
            w=self.w,
            p=p,
            gens=state["gen"],
            elapsed=time.perf_counter() - t0,
        )
        self.done.emit(a, snaps, meta)
