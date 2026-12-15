"""
Test setup: make the package importable from the repository root, read the
synthetic ND2 files with ``fake_nd2reader``, and draw figures off screen.
"""

import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)

for path in (TESTS_DIR, REPO_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import fake_nd2reader  # noqa: E402

fake_nd2reader.install()
