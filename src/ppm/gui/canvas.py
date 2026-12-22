"""Pixel canvas: ndarray -> QImage with nearest-neighbour scaling (Day-5 doc 3.4)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QWidget


def to_qimage(arr: np.ndarray) -> QImage:
    """Convert (H, W, 3) uint8 to a detached QImage.

    Three requirements: contiguous buffer, stride = 3*width, and ``copy()`` so
    the image does not point into a numpy buffer that may be freed.
    """
    a = np.ascontiguousarray(arr)
    h, w, _ = a.shape
    img = QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return img.copy()


class Canvas(QWidget):
    """Displays one frame at a time; the window owns playback timing."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._img: QImage | None = None
        self.setMinimumSize(320, 320)
        self.setAutoFillBackground(False)

    def set_frame(self, arr: np.ndarray) -> None:
        self._img = to_qimage(arr)
        self.update()

    def clear(self) -> None:
        self._img = None
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0))
        if self._img is None:
            painter.setPen(QColor(140, 140, 140))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "请选择源图和目标图")
            return

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        size = self._img.size()
        scale = min(self.width() / max(1, size.width()), self.height() / max(1, size.height()))
        w = max(1, int(size.width() * scale))
        h = max(1, int(size.height() * scale))
        painter.drawImage(QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h), self._img)
