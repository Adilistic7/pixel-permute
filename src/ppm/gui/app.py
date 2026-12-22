"""QApplication entry point: warm the kernel, then show the window (Day-5 doc 3.1)."""

from __future__ import annotations

import sys


def main(argv=None) -> int:
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(list(sys.argv if argv is None else argv))
    window = MainWindow()
    window.show()
    window.warmup_kernel()
    return int(app.exec())
