"""
Run the full pipeline on a synthetic dataset and record everything it wrote.

``run_scenario`` builds the dataset for one scenario, runs ``lipid_analysis``'s
command-line entry point on it in the current process, and returns a
"fingerprint": the contents of every Excel sheet, the pixels of every PNG and
TIFF, and the list of all files written. Two checkouts that produce equal
fingerprints behave the same on that scenario.

Three things are fixed for the run so that results repeat exactly:

- ``nd2reader`` is replaced by ``fake_nd2reader`` (the synthetic files are not
  real ND2 files).
- Matplotlib uses the non-interactive Agg backend, so ``plt.show()`` opens no
  window.
- ``numpy.random.default_rng()`` called without a seed gets seed 0. The peak
  fit draws random starting values from an unseeded generator, which otherwise
  changes the fitted numbers from run to run.

The pipeline's hard-coded reference size, ``target_shape=(2970, 2970)``, is
replaced with the synthetic image size so the test images can stay small. The
rest of ``cli.main`` runs unchanged.
"""

from __future__ import annotations

import hashlib
import os
import sys
from typing import Any

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

# Command-line flags per scenario: run some with --verbose and some without, so
# that both the verbose plots and the quiet, log-capturing path are exercised.
SCENARIO_FLAGS = {
    "standard": ["--verbose"],
    "lamp2_local": [],
    "cell_agnostic": ["--verbose"],
}

# Files whose bytes include a timestamp or are otherwise not reproducible.
# Their presence is recorded, not their contents.
UNCOMPARED_SUFFIXES = (".pdf", ".pptx")


def _prepare_environment(package_root: str) -> None:
    if TESTS_DIR not in sys.path:
        sys.path.insert(0, TESTS_DIR)
    sys.path.insert(0, package_root)

    import fake_nd2reader

    fake_nd2reader.install()

    import matplotlib

    matplotlib.use("Agg")

    import numpy as np

    original_default_rng = np.random.default_rng

    def seeded_default_rng(seed=None, *args, **kwargs):
        return original_default_rng(0 if seed is None else seed, *args, **kwargs)

    np.random.default_rng = seeded_default_rng
    np.random.seed(0)


def _fingerprint_dir(data_dir: str, input_files: set[str]) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import tifffile
    from PIL import Image

    outputs: dict[str, Any] = {}
    for dirpath, _dirnames, filenames in os.walk(data_dir):
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, data_dir).replace(os.sep, "/")
            if rel in input_files:
                continue
            lower = name.lower()
            if lower.endswith(".xlsx"):
                sheets = pd.read_excel(full, sheet_name=None)
                outputs[rel] = {"kind": "xlsx", "sheets": sheets}
            elif lower.endswith(".png"):
                arr = np.asarray(Image.open(full))
                outputs[rel] = {
                    "kind": "image",
                    "shape": arr.shape,
                    "dtype": str(arr.dtype),
                    "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                }
            elif lower.endswith((".tif", ".tiff")):
                arr = tifffile.imread(full)
                outputs[rel] = {
                    "kind": "image",
                    "shape": arr.shape,
                    "dtype": str(arr.dtype),
                    "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                }
            elif lower.endswith(UNCOMPARED_SUFFIXES):
                outputs[rel] = {"kind": "present"}
            else:
                with open(full, "rb") as fh:
                    outputs[rel] = {
                        "kind": "bytes",
                        "sha256": hashlib.sha256(fh.read()).hexdigest(),
                    }
    return outputs


def run_scenario(package_root: str, workdir: str, scenario: str) -> dict[str, Any]:
    """Run ``scenario`` with the ``lipid_analysis`` package found in ``package_root``."""
    _prepare_environment(package_root)

    from synthetic_data import SIZE, make_dataset

    config_path = make_dataset(workdir, scenario)
    data_dir = os.path.join(workdir, "data")
    input_files = set()
    for dirpath, _dirnames, filenames in os.walk(data_dir):
        for name in filenames:
            rel = os.path.relpath(os.path.join(dirpath, name), data_dir)
            input_files.add(rel.replace(os.sep, "/"))

    import lipid_analysis
    import lipid_analysis.cli as cli

    loaded_from = os.path.dirname(os.path.dirname(os.path.abspath(lipid_analysis.__file__)))
    if os.path.realpath(loaded_from) != os.path.realpath(package_root):
        raise RuntimeError(f"lipid_analysis was imported from {loaded_from}, not {package_root}")

    original_generate = cli.generate_reference_image

    def generate_small_reference(reference_file, output_path, **kwargs):
        kwargs["target_shape"] = (SIZE, SIZE)
        return original_generate(reference_file, output_path, **kwargs)

    cli.generate_reference_image = generate_small_reference

    old_argv = sys.argv
    sys.argv = ["lipid-analysis", "--config", config_path, *SCENARIO_FLAGS[scenario]]
    old_cwd = os.getcwd()
    os.chdir(workdir)
    try:
        cli.main()
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)

    return _fingerprint_dir(data_dir, input_files)
