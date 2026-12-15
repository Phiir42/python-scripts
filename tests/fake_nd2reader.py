"""
Stand-in for the ``nd2reader`` package, used only by the tests.

The synthetic datasets in ``synthetic_data.py`` are written as NumPy ``.npz``
archives with a ``.nd2`` extension. ``FakeND2Reader`` opens those archives and
offers the small part of the ``nd2reader.ND2Reader`` interface that
``lipid_analysis`` uses: ``sizes``, ``metadata["pixel_microns"]``,
``iter_axes``, ``default_coords``, ``filename``, ``get_frame_2D`` and use as a
context manager.

``install()`` registers this module under the name ``nd2reader`` so that
``from nd2reader import ND2Reader`` inside the package resolves to the fake,
whether or not the real package is installed.
"""

from __future__ import annotations

import sys
import types

import numpy as np


class FakeND2Reader:
    """Read a synthetic ``.nd2`` file (an ``.npz`` archive with a ``frames`` array).

    ``frames`` is a uint16 array of shape (V, C, Z, H, W): stage positions, channels,
    z-slices, rows, columns. ``pixel_microns`` is stored as a 0-d array.
    """

    def __init__(self, filename: str) -> None:
        self.filename = filename
        with np.load(filename) as data:
            self._frames = np.asarray(data["frames"])
            pixel_microns = float(data["pixel_microns"])
        v, c, z, h, w = self._frames.shape
        self.sizes = {"v": v, "c": c, "z": z, "y": h, "x": w, "t": 1}
        self.metadata = {"pixel_microns": pixel_microns}
        self.iter_axes = "v"
        self.default_coords = {"v": 0, "c": 0, "z": 0, "t": 0}

    def get_frame_2D(self, c: int = 0, t: int = 0, z: int = 0, x: int = 0, y: int = 0, v: int = 0):
        # nd2reader returns a pims Frame, an ndarray subclass in the file's own dtype
        # (16-bit integers for these microscopes). A plain uint16 copy behaves the same.
        return self._frames[v, c, z].copy()

    def close(self) -> None:
        pass

    def __enter__(self) -> FakeND2Reader:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def install() -> None:
    """Make ``import nd2reader`` return this stand-in."""
    module = types.ModuleType("nd2reader")
    module.ND2Reader = FakeND2Reader  # type: ignore[attr-defined]
    sys.modules["nd2reader"] = module


def write_nd2(path: str, frames: np.ndarray, pixel_microns: float) -> None:
    """Write a synthetic ``.nd2`` file that ``FakeND2Reader`` can open."""
    frames = np.clip(np.rint(np.asarray(frames, dtype=np.float64)), 0, 65535).astype(np.uint16)
    if frames.ndim != 5:
        raise ValueError(f"frames must have shape (V, C, Z, H, W), got {frames.shape}")
    with open(path, "wb") as fh:
        np.savez(fh, frames=frames, pixel_microns=np.float64(pixel_microns))
