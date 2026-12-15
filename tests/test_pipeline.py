"""
Unit checks of small pieces of the pipeline, and one full run on synthetic data.

The full run takes about two minutes; skip it with ``-m "not slow"``.
"""

import importlib
import json
import os
import pkgutil
import subprocess
import sys

import numpy as np
import pytest

import lipid_analysis
from lipid_analysis import cli, hyperspec
from lipid_analysis.segmentation import colocalize_labeled_objects

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)


def test_every_module_imports():
    for module in pkgutil.iter_modules(lipid_analysis.__path__):
        importlib.import_module(f"lipid_analysis.{module.name}")


def test_command_line_options():
    help_text = cli._build_parser().format_help()
    for flag in (
        "--config",
        "--debug_single",
        "--verbose",
        "--no_classify",
        "--classify_rules",
        "--root",
    ):
        assert flag in help_text


def test_series_wavenumbers_cover_the_ch_stretch():
    wavenumbers = hyperspec._series_wavenumbers()
    assert len(wavenumbers) == 32
    assert np.all(np.diff(wavenumbers) > 0)
    # Frame 9 is used as the 2850 cm^-1 image and frame 19 as the 2930 cm^-1 image.
    assert abs(wavenumbers[8] - 2850) < 15
    assert abs(wavenumbers[18] - 2930) < 15


def test_series_files_sort_by_number():
    names = ["S_Spectrum10.nd2", "S_Spectrum2.nd2", "S_Spectrum1.nd2"]
    assert sorted(names, key=hyperspec._series_index) == [
        "S_Spectrum1.nd2",
        "S_Spectrum2.nd2",
        "S_Spectrum10.nd2",
    ]


def test_zero_glitch_is_interpolated():
    y = np.array([10.0, 11.0, 12.0, 0.0, 14.0, 15.0, 16.0])
    repaired = hyperspec._repair_zero_glitches(y)
    assert repaired[3] == pytest.approx(13.0)
    assert np.array_equal(np.delete(repaired, 3), np.delete(y, 3))


def test_spectrum_without_glitches_is_unchanged():
    y = np.linspace(5.0, 9.0, 32)
    assert np.array_equal(hyperspec._repair_zero_glitches(y), y)


def test_colocalization_categories():
    cars = np.zeros((40, 40), dtype=bool)
    af = np.zeros((40, 40), dtype=bool)
    cars[2:8, 2:8] = True  # CARS only: pure lipid
    cars[20:26, 20:26] = True  # CARS on top of an AF object of similar size
    af[20:26, 21:27] = True
    af[30:36, 2:8] = True  # AF only: pure lipofuscin

    from skimage.measure import label

    pure_lipid, lipo_lipid, pure_lipo = colocalize_labeled_objects(
        label(cars), label(af), min_overlap=10
    )
    assert pure_lipid.max() == 1 and pure_lipid[4, 4] == 1
    assert lipo_lipid.max() == 1 and lipo_lipid[22, 22] == 1
    assert pure_lipo.max() == 1 and pure_lipo[32, 4] == 1


@pytest.mark.slow
def test_full_run_writes_the_expected_outputs(tmp_path):
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {TESTS_DIR!r})\n"
        "from pipeline_runner import run_scenario\n"
        f"fp = run_scenario({REPO_ROOT!r}, {str(tmp_path)!r}, 'standard')\n"
        "summary = {k: sorted(v['sheets']) for k, v in fp.items() if v['kind'] == 'xlsx'}\n"
        "print('RESULT' + json.dumps(summary))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=900
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT"))
    workbooks = json.loads(line[len("RESULT") :])

    assert "analysis_results.xlsx" in workbooks
    hyperspec_books = [k for k in workbooks if k.startswith("Hyperspectral_Results_")]
    assert hyperspec_books
    for name in hyperspec_books:
        assert {"Raw Data", "Normalized Data", "Peak Fits"} <= set(workbooks[name])
    assert workbooks["Hyperspectral_Myelin_AverageFits.xlsx"] == ["Myelin_Average_Fits"]
