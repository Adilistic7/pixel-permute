"""Pytest configuration: Qt runs headless for the GUI tests (Day-5 doc 10.7)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"
