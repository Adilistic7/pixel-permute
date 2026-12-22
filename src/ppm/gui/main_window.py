"""Main window: layout, parameter panel, previews, playback, export (doc 3.3-3.6).

The window owns Qt state only. Image preparation mirrors the CLI chain exactly:
``io.crop_square(x, y, zoom)`` -> ``io.resize(side)`` -> ``weights.build_weights``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .. import anim, io, weights
from ..fast import numba_available, warmup
from ..mapping import apply_assignment, expected_gens
from .canvas import Canvas, to_qimage
from .worker import SearchWorker

IDLE = "IDLE"
SEARCHING = "SEARCHING"
DONE = "DONE"
CANCELLED = "CANCELLED"

IMAGE_FILTER = "图片 (*.png *.jpg *.jpeg *.bmp *.webp)"
PREVIEW_PX = 256
PLAY_MODES = ("过程回放", "飞行插值")


class MainWindow(QMainWindow):
    """Three-column shell around the Day-1..4 pipeline."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("像素重排 · pixel-permute")
        self.resize(1280, 800)
        self.setMinimumSize(1024, 640)

        self._raw_src: np.ndarray | None = None
        self._raw_tgt: np.ndarray | None = None
        self._source_path = ""
        self._target_path = ""
        self._weights_path = ""
        self._out_dir = Path("out")
        self._max_snapshots = 1000
        self._worker: SearchWorker | None = None
        self._state = IDLE
        self._complete = False
        self._upscale_export = False

        self.result: np.ndarray | None = None
        self.result_assignment: np.ndarray | None = None
        self.snapshots: list[np.ndarray] = []
        self.meta: dict = {}

        self._run_src: np.ndarray | None = None
        self._run_tgt: np.ndarray | None = None
        self._frames: list[np.ndarray] = []
        self._frame_idx = 0

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(80)
        self._debounce.timeout.connect(self._refresh_previews)

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._advance_frame)

        self._build_ui()
        self._build_menu()
        self._set_state(IDLE)

    # ------------------------------------------------------------------ layout

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 0)
        outer.addWidget(splitter)

        status = QStatusBar(self)
        self.setStatusBar(status)
        self.status_label = QLabel("就绪")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(220)
        status.addWidget(self.status_label, 1)
        status.addPermanentWidget(self.progress)

    def _image_panel(self, title: str, prefix: str) -> tuple[QGroupBox, dict]:
        box = QGroupBox(title)
        layout = QVBoxLayout(box)

        button = QPushButton(f"选择{title}…")
        button.clicked.connect(lambda: self._choose_image(prefix))
        preview = QLabel("未选择")
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setMinimumSize(PREVIEW_PX, PREVIEW_PX)
        preview.setStyleSheet("background:#111; color:#888;")
        layout.addWidget(button)
        layout.addWidget(preview)

        sliders: dict[str, tuple[QSlider, QLabel]] = {}
        specs = (
            ("x", "x", -100, 100, 0),
            ("y", "y", -100, 100, 0),
            ("zoom", "zoom", 100, 300, 100),
        )
        for key, tag_text, lo, hi, default in specs:
            row = QHBoxLayout()
            tag = QLabel(tag_text)
            tag.setFixedWidth(44)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            slider.setValue(default)
            value = QLabel(f"{default / 100:.2f}")
            value.setFixedWidth(48)
            slider.valueChanged.connect(lambda v, lab=value: lab.setText(f"{v / 100:.2f}"))
            slider.valueChanged.connect(lambda _v: self._debounce.start())
            row.addWidget(tag)
            row.addWidget(slider)
            row.addWidget(value)
            layout.addLayout(row)
            sliders[key] = (slider, value)

        setattr(self, f"{prefix}_button", button)
        setattr(self, f"{prefix}_preview", preview)
        setattr(self, f"_{prefix}_sliders", sliders)
        return box, sliders

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        src_box, _ = self._image_panel("源图", "src")
        tgt_box, _ = self._image_panel("目标图", "tgt")
        layout.addWidget(src_box)
        layout.addWidget(tgt_box)
        layout.addStretch(1)
        return panel

    def _build_center_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.canvas = Canvas()
        layout.addWidget(self.canvas, 1)

        controls = QHBoxLayout()
        self.play_button = QPushButton("▶ 播放")
        self.play_button.clicked.connect(self._toggle_play)
        self.stop_button = QPushButton("■ 停止")
        self.stop_button.clicked.connect(self._stop_play)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(list(PLAY_MODES))
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(12)
        self.fps_spin.valueChanged.connect(self._on_fps_changed)
        controls.addWidget(self.play_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.mode_combo)
        controls.addWidget(QLabel("fps"))
        controls.addWidget(self.fps_spin)
        controls.addStretch(1)
        layout.addLayout(controls)

        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel("帧"))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self._on_frame_slider)
        frame_row.addWidget(self.frame_slider, 1)
        self.frame_label = QLabel("0 / 0")
        self.frame_label.setFixedWidth(80)
        frame_row.addWidget(self.frame_label)
        layout.addLayout(frame_row)
        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        params = QGroupBox("参数")
        form = QFormLayout(params)
        self.side_combo = QComboBox()
        self.side_combo.setEditable(True)
        self.side_combo.addItems(["32", "64", "128", "256"])
        self.side_combo.setCurrentText("128")
        self.p_slider = QSlider(Qt.Orientation.Horizontal)
        self.p_slider.setRange(5, 40)
        self.p_slider.setValue(13)
        self.p_value = QLabel("13")
        self.p_slider.valueChanged.connect(lambda v: self.p_value.setText(str(v)))
        p_row = QHBoxLayout()
        p_row.addWidget(self.p_slider, 1)
        p_row.addWidget(self.p_value)
        self.weights_combo = QComboBox()
        self.weights_combo.addItems(["auto", "uniform", "file"])
        self.strength_spin = QDoubleSpinBox()
        self.strength_spin.setRange(0.0, 1.0)
        self.strength_spin.setSingleStep(0.05)
        self.strength_spin.setDecimals(2)
        self.strength_spin.setValue(0.80)
        self.wmin_spin = QSpinBox()
        self.wmin_spin.setRange(1, 254)
        self.wmin_spin.setValue(64)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2**31 - 1)
        self.engine_combo = QComboBox()
        self.engine_combo.addItems(["auto", "numba", "py"])
        self.weights_button = QPushButton("选择权重文件…")
        self.weights_button.clicked.connect(self._choose_weights)
        self.weights_label = QLabel("未选择")
        self.weights_label.setStyleSheet("color:#888;")
        self.weights_combo.currentTextChanged.connect(self._on_weights_mode_changed)

        form.addRow("边长", self.side_combo)
        form.addRow("P", p_row)
        form.addRow("权重", self.weights_combo)
        form.addRow("strength", self.strength_spin)
        form.addRow("最小权重", self.wmin_spin)
        form.addRow("seed", self.seed_spin)
        form.addRow("引擎", self.engine_combo)
        form.addRow(self.weights_button)
        form.addRow(self.weights_label)
        layout.addWidget(params)

        self.run_button = QPushButton("运行")
        self.run_button.clicked.connect(self._on_run)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self._on_cancel)
        layout.addWidget(self.run_button)
        layout.addWidget(self.cancel_button)

        self.export_png_button = QPushButton("导出 PNG")
        self.export_png_button.clicked.connect(self._on_export_png)
        self.export_gif_button = QPushButton("导出 GIF")
        self.export_gif_button.clicked.connect(self._on_export_gif)
        self.export_json_button = QPushButton("导出记录 run.json")
        self.export_json_button.clicked.connect(self._on_export_json)
        self.upscale_check = QCheckBox("导出 PNG ×4 放大")
        self.upscale_check.toggled.connect(lambda on: setattr(self, "_upscale_export", bool(on)))
        for widget in (
            self.weights_button,
            self.weights_label,
            self.upscale_check,
            self.export_png_button,
            self.export_gif_button,
            self.export_json_button,
        ):
            layout.addWidget(widget)
        layout.addStretch(1)
        self._on_weights_mode_changed(self.weights_combo.currentText())
        return panel

    def _on_weights_mode_changed(self, mode: str) -> None:
        visible = mode == "file"
        self.weights_button.setVisible(visible)
        self.weights_label.setVisible(visible)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        for text, slot in (
            ("选择源图…", lambda: self._choose_image("src")),
            ("选择目标图…", lambda: self._choose_image("tgt")),
        ):
            action = QAction(text, self)
            action.triggered.connect(slot)
            file_menu.addAction(action)
        file_menu.addSeparator()
        quit_action = QAction("退出", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        help_menu = self.menuBar().addMenu("帮助")
        about = QAction("关于", self)
        about.triggered.connect(self._on_about)
        help_menu.addAction(about)

    # ------------------------------------------------------------- image input

    def _choose_image(self, prefix: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", IMAGE_FILTER)
        if not path:
            return
        self.load_image(prefix, path)

    def load_image(self, prefix: str, path: str) -> None:
        try:
            raw = io.load_rgb(path)
        except OSError as exc:
            QMessageBox.critical(self, "无法读取图片", f"{path}\n{exc}")
            return
        if prefix == "src":
            self._raw_src = raw
            self._source_path = path
        else:
            self._raw_tgt = raw
            self._target_path = path
        self._refresh_previews()
        self._set_state(self._state)

    def _choose_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择权重文件", "", "权重 (*.npy *.png *.jpg *.jpeg *.bmp)")
        if path:
            self._weights_path = path
            self.weights_label.setText(Path(path).name)

    def set_raw(self, raw_src: np.ndarray, raw_tgt: np.ndarray) -> None:
        """Test hook: inject already-loaded images."""
        self._raw_src = np.asarray(raw_src, dtype=np.uint8)
        self._raw_tgt = np.asarray(raw_tgt, dtype=np.uint8)
        self._source_path = "memory://source"
        self._target_path = "memory://target"
        self._refresh_previews()
        self._set_state(IDLE)

    def set_params(self, **kw) -> None:
        """Test hook: set controls to the given parameters."""
        if "side" in kw:
            self.side_combo.setCurrentText(str(int(kw["side"])))
        if "proximity" in kw:
            self.p_slider.setValue(int(kw["proximity"]))
        if "weights_mode" in kw:
            self.weights_combo.setCurrentText(str(kw["weights_mode"]))
        if "weight_strength" in kw:
            self.strength_spin.setValue(float(kw["weight_strength"]))
        if "weight_min" in kw:
            self.wmin_spin.setValue(int(kw["weight_min"]))
        if "seed" in kw:
            self.seed_spin.setValue(int(kw["seed"]))
        if "engine" in kw:
            self.engine_combo.setCurrentText(str(kw["engine"]))
        if "source_crop" in kw:
            self._apply_crop(self._src_sliders, kw["source_crop"])
        if "target_crop" in kw:
            self._apply_crop(self._tgt_sliders, kw["target_crop"])
        if "max_snapshots" in kw:
            self._max_snapshots = max(2, int(kw["max_snapshots"]))
        if "source_path" in kw:
            self._source_path = str(kw["source_path"])
        if "target_path" in kw:
            self._target_path = str(kw["target_path"])
        if "out_dir" in kw:
            self._out_dir = Path(kw["out_dir"])
        if "weights_path" in kw:
            self._weights_path = str(kw["weights_path"])
            self.weights_label.setText(Path(self._weights_path).name)
        self._refresh_previews()

    def _apply_crop(self, sliders: dict, triple) -> None:
        x, y, zoom = triple
        sliders["x"][0].setValue(int(round(float(x) * 100)))
        sliders["y"][0].setValue(int(round(float(y) * 100)))
        sliders["zoom"][0].setValue(int(round(float(zoom) * 100)))

    def _crop_of(self, sliders: dict) -> tuple[float, float, float]:
        return (
            sliders["x"][0].value() / 100.0,
            sliders["y"][0].value() / 100.0,
            sliders["zoom"][0].value() / 100.0,
        )

    def _refresh_previews(self) -> None:
        for raw, label in ((self._raw_src, self.src_preview), (self._raw_tgt, self.tgt_preview)):
            if raw is None:
                label.setText("未选择")
                label.setPixmap(QPixmap())
                continue
            sliders = self._src_sliders if raw is self._raw_src else self._tgt_sliders
            x, y, zoom = self._crop_of(sliders)
            preview = io.resize(io.crop_square(raw, x=x, y=y, scale=zoom), PREVIEW_PX)
            label.setPixmap(QPixmap.fromImage(to_qimage(preview)))

    # -------------------------------------------------------------- preparation

    def _resolve_engine(self) -> str:
        engine = self.engine_combo.currentText()
        if engine == "auto":
            return "numba" if numba_available() else "py"
        if engine == "numba" and not numba_available():
            raise ValueError("未安装 numba：pip install 'numba>=0.59'，或把引擎改回 auto/py")
        return engine

    def _prepare(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        if self._raw_src is None or self._raw_tgt is None:
            raise ValueError("请先选择源图和目标图")
        side_text = self.side_combo.currentText().strip()
        try:
            side = int(side_text)
        except ValueError as exc:
            raise ValueError(f"边长必须是整数，当前为 {side_text!r}") from exc
        if not 8 <= side <= 512:
            raise ValueError(f"边长必须在 8..512 之间，当前为 {side}")

        src_crop = self._crop_of(self._src_sliders)
        tgt_crop = self._crop_of(self._tgt_sliders)
        src = io.resize(io.crop_square(self._raw_src, x=src_crop[0], y=src_crop[1], scale=src_crop[2]), side)
        tgt = io.resize(io.crop_square(self._raw_tgt, x=tgt_crop[0], y=tgt_crop[1], scale=tgt_crop[2]), side)

        n = side * side
        mode = self.weights_combo.currentText()
        if mode == "uniform":
            w = np.full(n, 255, dtype=np.int64)
        elif mode == "file":
            if not self._weights_path:
                raise ValueError("权重模式为 file，但没有选择权重文件")
            w = weights.load_weights(self._weights_path, side)
        else:
            w = weights.build_weights(tgt, strength=self.strength_spin.value(), w_min=self.wmin_spin.value())

        params = {
            "side": side,
            "proximity": int(self.p_slider.value()),
            "weights_mode": mode,
            "weight_strength": float(self.strength_spin.value()),
            "weight_min": int(self.wmin_spin.value()),
            "seed": int(self.seed_spin.value()),
            "engine": self._resolve_engine(),
            "source_crop": list(src_crop),
            "target_crop": list(tgt_crop),
            "max_snapshots": int(self._max_snapshots),
            "preview_stride": 4,
            "source_path": self._source_path,
            "target_path": self._target_path,
            "out_dir": str(self._out_dir),
        }
        return src, tgt, w, params

    # ------------------------------------------------------------- search flow

    def _can_run(self) -> bool:
        return self._raw_src is not None and self._raw_tgt is not None

    def _on_run(self) -> None:
        try:
            src, tgt, w, params = self._prepare()
        except (ValueError, OSError) as exc:
            QMessageBox.critical(self, "无法运行", str(exc))
            return

        self._run_src, self._run_tgt = src, tgt
        self._reset_result()
        worker = SearchWorker(src, tgt, w, params)
        worker.progressed.connect(self._on_progress)
        worker.preview.connect(self._on_preview)
        worker.done.connect(self._on_done)
        worker.cancelled.connect(self._on_cancelled)
        worker.failed.connect(self._on_failed)
        self._worker = worker
        self.progress.setValue(0)
        self.status_label.setText("搜索中…")
        if params["engine"] == "py":
            self.status_label.setText("搜索中…（纯 Python 引擎较慢，建议 side ≤ 64 或安装 numba）")
        self._set_state(SEARCHING)
        worker.start()

    def _on_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.cancel_button.setEnabled(False)
            self.status_label.setText("正在取消…")

    def _on_progress(self, gen: int, max_dist: int, swapped: int, elapsed: float) -> None:
        side = int(self._run_src.shape[0]) if self._run_src is not None else 128
        pct = min(99, int(gen / max(1, expected_gens(side)) * 100))
        self.progress.setValue(pct)
        self.status_label.setText(
            f"gen={gen}  max_dist={max_dist}  swapped={swapped}  elapsed={elapsed:.1f}s"
        )

    def _on_preview(self, img: np.ndarray) -> None:
        if self._state == SEARCHING:
            self.canvas.set_frame(img)

    def _on_done(self, assignment: np.ndarray, snapshots, meta: dict) -> None:
        self._finish(assignment, snapshots, meta, complete=True)

    def _on_cancelled(self, partial: np.ndarray, meta: dict) -> None:
        self._finish(partial, [], meta, complete=False)

    def _on_failed(self, message: str) -> None:
        self._worker = None
        self._set_state(IDLE)
        self.progress.setValue(0)
        self.status_label.setText("失败")
        QMessageBox.critical(self, "运行失败", message)

    def _finish(self, assignment, snapshots, meta: dict, *, complete: bool) -> None:
        self._worker = None
        if assignment is None:
            return
        self.result_assignment = np.asarray(assignment, dtype=np.int32).copy()
        self.snapshots = list(snapshots)
        self.meta = dict(meta)
        self._complete = bool(complete)
        self.result = apply_assignment(self._run_src, self.result_assignment)
        self.canvas.set_frame(self.result)
        self.progress.setValue(100)
        state = DONE if complete else CANCELLED
        if complete:
            self.status_label.setText(
                f"完成：gen={meta.get('gens', 0)}  "
                f"elapsed={meta.get('elapsed_s', 0.0):.2f}s  "
                f"final_cost={meta.get('final_cost', 0):.3e}"
            )
        else:
            self.status_label.setText(
                f"已取消：gen={meta.get('gens', 0)} 结果仍可导出 PNG / run.json"
            )
        self._rebuild_frames()
        self._set_state(state)

    def _reset_result(self) -> None:
        self.result = None
        self.result_assignment = None
        self.snapshots = []
        self.meta = {}
        self._complete = False
        self._frames = []
        self._frame_idx = 0
        self._pause()
        self.canvas.clear()
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.blockSignals(False)
        self.frame_label.setText("0 / 0")
        self.progress.setValue(0)

    # ---------------------------------------------------------------- playback

    def _rebuild_frames(self) -> None:
        self._pause()
        mode = self.mode_combo.currentText()
        frames: list[np.ndarray] = []
        try:
            if mode == PLAY_MODES[0] and self.snapshots:
                frames = anim.process_frames(self._run_src, self.snapshots, frames=60)
            elif mode == PLAY_MODES[1] and self.result_assignment is not None:
                frames = anim.fly_frames(self._run_src, self.result_assignment, frames=90)
        except ValueError:
            frames = []
        self._frames = frames
        self._frame_idx = 0
        self.fps_spin.setValue(12 if mode == PLAY_MODES[0] else 20)
        if frames:
            self.frame_slider.blockSignals(True)
            self.frame_slider.setRange(0, len(frames) - 1)
            self.frame_slider.setValue(0)
            self.frame_slider.blockSignals(False)
            self._show_frame(0)
        else:
            self.frame_slider.blockSignals(True)
            self.frame_slider.setRange(0, 0)
            self.frame_slider.blockSignals(False)
            self.frame_label.setText("0 / 0")

    def _on_mode_changed(self, _index: int) -> None:
        if self.result_assignment is None:
            return
        self._rebuild_frames()
        self._set_state(self._state)

    def _toggle_play(self) -> None:
        if self._play_timer.isActive():
            self._pause()
            return
        if not self._frames:
            return
        self._play_timer.setInterval(max(1, 1000 // max(1, self.fps_spin.value())))
        self._play_timer.start()
        self.play_button.setText("⏸ 暂停")

    def _stop_play(self) -> None:
        self._pause()
        if self._frames:
            self._show_frame(0)

    def _pause(self) -> None:
        self._play_timer.stop()
        self.play_button.setText("▶ 播放")

    def _advance_frame(self) -> None:
        if not self._frames:
            return
        self._frame_idx = (self._frame_idx + 1) % len(self._frames)
        self._show_frame(self._frame_idx)

    def _show_frame(self, idx: int) -> None:
        if not self._frames:
            return
        self.canvas.set_frame(self._frames[idx])
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(idx)
        self.frame_slider.blockSignals(False)
        self.frame_label.setText(f"{idx + 1} / {len(self._frames)}")

    def _on_frame_slider(self, value: int) -> None:
        if not self._frames:
            return
        self._pause()
        self._frame_idx = int(value)
        self._show_frame(self._frame_idx)

    def _on_fps_changed(self, value: int) -> None:
        if self._play_timer.isActive():
            self._play_timer.setInterval(max(1, 1000 // max(1, int(value))))

    # ----------------------------------------------------------------- exports

    def export_result(self, path, *, upscale: bool | None = None) -> Path:
        if self.result is None:
            raise ValueError("还没有结果可导出")
        out = Path(path)
        use_upscale = self._upscale_export if upscale is None else bool(upscale)
        img = anim.upsample_nearest(self.result, 4) if use_upscale else self.result
        io.save_rgb(img, str(out))
        return out

    def export_process_gif(self, path, *, frames: int = 60, fps: float = 12, scale: int = 4) -> Path:
        if not self._complete or len(self.snapshots) < 2:
            raise ValueError("快照不完整（运行被取消），不能导出 GIF")
        return anim.render_process_gif(
            self._run_src, self.snapshots, path, frames=frames, fps=fps, scale=scale
        )

    def export_fly_gif(self, path, *, frames: int = 90, fps: float = 20, scale: int = 4) -> Path:
        if not self._complete or self.result_assignment is None:
            raise ValueError("结果不完整（运行被取消），不能导出 GIF")
        return anim.render_fly_gif(
            self._run_src, self.result_assignment, path, frames=frames, fps=fps, scale=scale
        )

    def export_run_json(self, path) -> Path:
        if not self.meta:
            raise ValueError("还没有运行记录")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    def _on_export_png(self) -> None:
        if self.result is None:
            QMessageBox.information(self, "导出", "还没有结果可导出")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出结果 PNG", "result.png", "PNG (*.png)")
        if not path:
            return
        try:
            self.export_result(path)
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        self.status_label.setText(f"已导出 {path}")

    def _on_export_gif(self) -> None:
        if not self._complete:
            QMessageBox.information(self, "导出", "运行被取消，快照不完整，不能导出 GIF")
            return
        directory = QFileDialog.getExistingDirectory(self, "选择 GIF 输出目录", str(self._out_dir))
        if not directory:
            return
        out_dir = Path(directory)
        try:
            self.export_process_gif(out_dir / "process.gif")
            self.export_fly_gif(out_dir / "fly.gif")
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        self.status_label.setText(f"已导出 {out_dir / 'process.gif'} 与 fly.gif")

    def _on_export_json(self) -> None:
        if not self.meta:
            QMessageBox.information(self, "导出", "还没有运行记录")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出运行记录", "run.json", "JSON (*.json)")
        if not path:
            return
        try:
            self.export_run_json(path)
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        self.status_label.setText(f"已导出 {path}")

    # -------------------------------------------------------------- state machine

    def _set_state(self, state: str) -> None:
        self._state = state
        searching = state == SEARCHING
        finished = state in (DONE, CANCELLED) and self.result is not None
        playable = finished and bool(self._frames)
        self.run_button.setEnabled(not searching and self._can_run())
        self.cancel_button.setEnabled(searching)
        self.play_button.setEnabled(playable)
        self.stop_button.setEnabled(playable)
        self.frame_slider.setEnabled(playable)
        self.mode_combo.setEnabled(finished)
        self.export_png_button.setEnabled(finished)
        self.export_json_button.setEnabled(finished)
        self.export_gif_button.setEnabled(finished and self._complete)

    def warmup_kernel(self) -> None:
        """Compile the accelerator while the window shows a waiting message."""
        self.status_label.setText("正在预热内核…")
        QApplication.processEvents()
        warmup()
        self.status_label.setText("就绪")

    # ---------------------------------------------------------------- test hooks

    def run_sync(self) -> dict:
        """Run the current parameters synchronously (tests only)."""
        src, tgt, w, params = self._prepare()
        self._run_src, self._run_tgt = src, tgt
        self._reset_result()
        worker = SearchWorker(src, tgt, w, params)
        captured: dict = {}
        worker.done.connect(lambda a, snaps, meta: captured.update(assignment=a, snapshots=snaps, meta=meta))
        worker.cancelled.connect(lambda a, meta: captured.update(assignment=a, snapshots=[], meta=meta))
        worker.failed.connect(lambda msg: captured.update(error=msg))
        worker.run()
        if "error" in captured:
            raise RuntimeError(captured["error"])
        complete = not bool(captured.get("meta", {}).get("cancelled", False))
        self._finish(
            captured.get("assignment"),
            captured.get("snapshots", []),
            captured.get("meta", {}),
            complete=complete,
        )
        return self.meta

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._pause()
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        self._worker = None
        super().closeEvent(event)

    def _on_about(self) -> None:
        from .. import __version__

        QMessageBox.about(
            self,
            "关于",
            f"像素重排 pixel-permute {__version__}\n结构来自目标图，颜色来自源图。",
        )
