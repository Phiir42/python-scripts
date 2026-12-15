# Lipid analysis pipeline

Python code that quantifies lipid droplets, lipofuscin and myelin in brain tissue imaged
with CARS microscopy and fluorescence on a Nikon microscope (ND2 files). It is used for
the CARS study of Alzheimer's disease tissue.

## Layout

| Path | Contents |
| --- | --- |
| `lipid_analysis/` | The pipeline package. Run it with `python -m lipid_analysis`. |
| `config_files/` | One config file per tissue section (`config_AD3a.py` … `config_AD4f.py`, plus the ovarian runs). |
| `run_batch.py` | Runs the pipeline once per config file matching a pattern. |
| `run_debug.py` | Runs the pipeline from an IDE such as Spyder. |
| `auxillary_scripts/` | Stand-alone scripts that combine and plot the pipeline's Excel outputs. |
| `tests/` | Checks that the pipeline's outputs do not change (see below). |

## What one run does

`python -m lipid_analysis --config config_files/config_AD3a.py` reads the folder named by
`config["paths"]["data_directory"]` and:

1. Builds a flat-field reference image from `Reference.nd2` and saves `Reference.tif`.
2. Pairs each fluorescence ND2 with its CARS ND2 (`filepairing.py`) and, for every stage
   position, segments cells, CARS droplets, autofluorescent (lipofuscin) objects, myelin and
   optionally LAMP2 in 3-D (`analysis.py`, `segmentation.py`).
3. Sorts each droplet into pure lipid, lipid with lipofuscin, or pure lipofuscin, and as
   intracellular or extracellular.
4. For each hyperspectral folder (32 frames, about 2780 to 3040 cm⁻¹), measures the
   spectrum of every droplet, fits the CH-stretch peaks (`peakfit.py`) and computes a
   myelin average spectrum (`hyperspec.py`).
5. Classifies the hyperspectral droplets with the rules in `classify_rules.py`
   (skip with `--no_classify`).
6. Writes `analysis_results.xlsx`, one `Hyperspectral_Results_<folder>.xlsx` per
   hyperspectral folder and `Hyperspectral_Myelin_AverageFits.xlsx`.

Other options: `--verbose` shows debug logs and figures, `--root` replaces the root of
every absolute path in the config, and `--classify_rules` points to a JSON file of
classification thresholds.

## Modules

| Module | Purpose |
| --- | --- |
| `cli.py` | Command-line options and the order of the steps above. |
| `config_utils.py`, `path_utils.py` | Load a config file and rewrite its paths. |
| `constants.py` | Channel index of the CARS image and the debug switches. |
| `reference.py` | Reference (flat-field) image. |
| `filepairing.py` | Parse ND2 file names and pair fluorescence with CARS files. |
| `filters.py` | East-shadows correction of CARS images. |
| `imaging.py` | Image stacks, projections and fluorescence composites. |
| `segmentation.py` | Cell masks, focus (droplet) detection and droplet/lipofuscin colocalization. |
| `analysis.py` | Per-position 3-D quantification of the paired files. |
| `hyperspec.py` | Hyperspectral series: droplet spectra, alignment, peak fits, myelin average. |
| `hyperspec_features.py` | Spectral features used by the classification rules. |
| `peakfit.py` | CARS peak model and fitting (needs `lmfit`). |
| `classify_rules.py`, `postclassify.py` | Rule-based classification of fitted droplets. |
| `io_utils.py`, `visualize.py`, `debug_utils.py`, `runtime.py` | Excel output, figures, debug images and log capture. |

## Requirements

Python 3.10 or later with numpy, scipy, pandas, openpyxl, scikit-image, matplotlib,
opencv-python, tifffile, pillow, nd2reader and lmfit. `python-pptx` is optional (it saves
the peak-fit debug plots as slides), and `seaborn` is used by one auxiliary script.

## Checks

The tests run the whole pipeline on small synthetic datasets. A fake `nd2reader` reads the
synthetic files, so the tests need no microscope data and no nd2reader installation.

```
pip install pytest
python -m pytest tests
```

`tests/compare_versions.py` runs the pipeline from two checkouts on the same three
synthetic datasets and reports any difference in the Excel sheets or images:

```
python tests/compare_versions.py --before path/to/old/checkout --after .
```

Each dataset takes about two minutes. The synthetic data exercise the code paths but not
the real image statistics, so a change that matters should also be checked on one real
dataset before and after.

Formatting and lint use ruff with the settings in `pyproject.toml`:

```
ruff format .
ruff check .
```
