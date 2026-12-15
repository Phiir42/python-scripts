"""
Synthetic datasets for the pipeline tests.

``make_dataset(root, scenario)`` writes a data directory laid out like a real
sample folder (a ``Reference.nd2``, paired fluorescence and CARS ND2 files, and
hyperspectral series folders) plus a matching config file, and returns the
config path. The images are simple: noisy backgrounds with Gaussian blobs for
lipid droplets and autofluorescent granules, discs for cells and nuclei, and
stripes for myelin. They are built so that every branch the pipeline takes on
real data (pure lipid, lipid with lipofuscin, pure lipofuscin, intracellular
and extracellular objects, myelin) has some objects to work on.

All randomness comes from a fixed seed, so the same scenario always produces
the same bytes.

Scenarios
---------
standard
    Like the AD3 configs: DAPI, IBA1, autofluorescence and GFAP; triangle
    thresholds; one microglia and one astrocyte stack; one hyperspectral series.
lamp2_local
    Adds a LAMP2 channel, uses the local and Sauvola threshold methods and an
    astrocyte hyperspectral series.
cell_agnostic
    Hyperspectral processing with ``hyperspec_params.cell_agnostic = True``.
"""

from __future__ import annotations

import os
import pprint

import numpy as np
from fake_nd2reader import write_nd2

SCENARIOS = ("standard", "lamp2_local", "cell_agnostic")

SIZE = 256  # image height and width in pixels
REFERENCE_SIZE = 160  # smaller than SIZE, so the reference image is tiled up to SIZE
N_Z = 3
N_POSITIONS = 2
PIXEL_MICRONS = 0.1
CARS_CHANNEL = 2  # lipid_analysis.constants.CARS_CH
N_WAVENUMBERS = 32

# Fluorescence channel order in the synthetic fluorescence files.
BASE_CHANNELS = {"DAPI": 0, "IBA1": 1, "Autofluorescence": 2, "GFAP": 3}


# ----------------------------------------------------------------------------- shapes


def _grid() -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    return yy.astype(np.float64), xx.astype(np.float64)


def _blob(cy: float, cx: float, sigma: float) -> np.ndarray:
    yy, xx = _grid()
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma**2))


def _disc(cy: float, cx: float, radius: float, soft: float = 3.0) -> np.ndarray:
    yy, xx = _grid()
    r = np.hypot(yy - cy, xx - cx)
    return 1.0 / (1.0 + np.exp((r - radius) / soft))


def _stripe(offset: float, slope: float, half_width: float) -> np.ndarray:
    yy, xx = _grid()
    dist = np.abs(yy - (slope * xx + offset)) / np.hypot(1.0, slope)
    return np.exp(-(dist**2) / (2.0 * half_width**2))


def _z_weight(z: int, centre: float = 1.0, width: float = 1.2) -> float:
    return float(np.exp(-((z - centre) ** 2) / (2.0 * width**2)))


# ----------------------------------------------------------------------------- layout


def _layout(position: int) -> dict[str, list]:
    """Object positions for one stage position. Position 1 is the one imaged
    hyperspectrally, so its droplets are the ones the series is built from."""
    rng = np.random.default_rng(100 + position)
    shift = 20 * position
    cells = [(70 + shift, 70), (80, 180 - shift // 2), (185, 110 + shift)]
    droplets = []
    for cy, cx in cells:
        for _ in range(3):
            droplets.append(
                (cy + rng.uniform(-22, 22), cx + rng.uniform(-22, 22), rng.uniform(2.2, 3.4))
            )
    for _ in range(4):  # extracellular droplets
        droplets.append((rng.uniform(15, 240), rng.uniform(15, 240), rng.uniform(2.2, 3.2)))
    # Autofluorescent granules: on top of every third droplet, plus a few on their own.
    lipofuscin = [
        (cy + 0.5, cx - 0.5, s * 0.9) for i, (cy, cx, s) in enumerate(droplets) if i % 3 == 0
    ]
    for _ in range(4):
        lipofuscin.append((rng.uniform(20, 235), rng.uniform(20, 235), rng.uniform(2.0, 3.0)))
    stripes = [(30.0 + 15 * position, 0.35, 4.0), (150.0 - 10 * position, -0.2, 3.5)]
    return {"cells": cells, "droplets": droplets, "lipofuscin": lipofuscin, "stripes": stripes}


# ----------------------------------------------------------------------------- images


def _noise(rng: np.random.Generator, level: float) -> np.ndarray:
    return rng.normal(0.0, level, size=(SIZE, SIZE))


def _cars_image(layout: dict, z: int, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    img = 220.0 + _noise(rng, 12.0)
    for offset, slope, hw in layout["stripes"]:
        img += 160.0 * _stripe(offset, slope, hw)
    w = _z_weight(z)
    for cy, cx, s in layout["droplets"]:
        img += scale * 1300.0 * w * _blob(cy, cx, s)
    return img


def _fluorescence_image(
    layout: dict, marker: str, z: int, rng: np.random.Generator, n_lamp2: int = 0
) -> np.ndarray:
    w = _z_weight(z, width=1.6)
    img = 120.0 + _noise(rng, 10.0)
    if marker == "DAPI":
        for cy, cx in layout["cells"]:
            img += 1400.0 * w * _disc(cy + 4, cx - 3, 11.0, soft=1.5)
    elif marker == "IBA1":
        for cy, cx in layout["cells"][:2]:
            img += 1600.0 * w * _disc(cy, cx, 38.0)
    elif marker == "GFAP":
        for cy, cx in layout["cells"][1:]:
            img += 1100.0 * w * _disc(cy, cx, 36.0)
    elif marker == "Autofluorescence":
        for cy, cx, s in layout["lipofuscin"]:
            img += 1100.0 * w * _blob(cy, cx, s)
        cy, cx = 230.0, 30.0  # one bright, saturated granule cluster that should be removed
        img += 4000.0 * _blob(cy, cx, 5.0)
    elif marker == "LAMP2":
        for cy, cx, s in layout["droplets"][:n_lamp2]:
            img += 900.0 * w * _blob(cy + 1, cx + 1, s + 1.0)
    else:
        raise ValueError(marker)
    return img


def _spectrum_weights() -> tuple[np.ndarray, np.ndarray]:
    """Relative CARS intensity of droplets and myelin at each of the 32 wavenumbers."""
    lam = 801.0 - 0.5 * np.arange(N_WAVENUMBERS)
    k = 1.0e7 * (1.0 / lam - 1.0 / 1031.0)

    def lorentz(x0: float, w: float) -> np.ndarray:
        return 1.0 / (1.0 + ((k - x0) / w) ** 2)

    droplet = 0.15 + 1.0 * lorentz(2850, 14) + 0.55 * lorentz(2885, 16) + 0.35 * lorentz(2930, 20)
    myelin = 0.25 + 0.6 * lorentz(2850, 16) + 0.8 * lorentz(2930, 25)
    return droplet / droplet.max(), myelin / myelin.max()


# ----------------------------------------------------------------------------- config


def _config(data_dir: str, scenario: str, channel_map: dict[str, int]) -> dict:
    fluorescence_markers = ["DAPI", "IBA1", "GFAP", "Autofluorescence"]
    marker_thresholds = {
        "IBA1": {"threshold_method": "triangle", "offset": 0.9},
        "GFAP": {"threshold_method": "triangle", "offset": 0.95},
    }
    if scenario == "lamp2_local":
        fluorescence_markers.append("LAMP2")
        marker_thresholds = {
            "IBA1": {"threshold_method": "local", "offset": 0.0},
            "GFAP": {"threshold_method": "sauvola", "offset": 1.0},
        }

    config: dict = {
        "file_keywords": {
            "magnification_keyword": "100X",
            "fluorescence_markers": fluorescence_markers,
            "cars_keyword": "CARS2850",
            "stacks_keywords": ["Microglia", "Astrocytes"],
            "hyperspectral_keyword": "Spectrum",
        },
        "channel_map": dict(channel_map),
        "cell_markers": ["IBA1", "GFAP"],
        "marker_thresholds": marker_thresholds,
        "morphology_params": {
            "fluorescence_params": {
                "cell_size": 2000,
                "min_size": 500,
                "closing_radius": 6,
                "gaussian_sigma": 2,
                "fill_holes": True,
                "threshold_method": "otsu",
                "offset": 1.0,
                "bad_slice_frac_threshold": 0.55,
                "bad_slice_max_components": None,
                "bad_slice_use_mip_if_fraction_over": 0.34,
                "clip_to_mip_mask": True,
            },
            "nuclei_params": {
                "cell_size": 300,
                "min_size": 100,
                "closing_radius": 3,
                "gaussian_sigma": 2,
                "fill_holes": True,
                "threshold_method": "triangle",
                "offset": 1.0,
            },
            "foci_params": {
                "sigma": 0,
                "min_distance": 6,
                "min_size": 8,
                "std_dev_multiplier": 3,
                "remove_saturated": True,
                "saturation_threshold": 2500,
                "saturated_min_size": 5000,
            },
            "foci_params_hyperspectral": {
                "sigma": 2,
                "min_distance": 6,
                "min_size": 8,
                "std_dev_multiplier": 3,
                "remove_saturated": False,
                "saturation_threshold": 2500,
                "saturated_min_size": 5000,
            },
            "autofluorescence_params": {
                "sigma": 1.5,
                "min_distance": 6,
                "min_size": 8,
                "std_dev_multiplier": 3,
                "remove_saturated": True,
                "saturation_threshold": 2500,
                "saturated_min_size": 30,
                "separate_objects": True,
                "morph_op": "opening",
                "morph_radius": 1,
            },
        },
        "colormaps": {
            "DAPI": (0, 0, 255),
            "IBA1": (0, 255, 0),
            "Autofluorescence": (255, 0, 0),
            "GFAP": (255, 0, 255),
            "DEFAULT": (255, 255, 255),
        },
        "paths": {"data_directory": data_dir},
        "stack_offset": {"DAPI": 0, "IBA1": 0, "GFAP": 0},
        "cell_marker_map": {"Microglia": ["IBA1"], "Astrocytes": ["GFAP"]},
        "hyperspectral_folder_map": {
            "astrocyte": {"label": "Astrocytes", "markers": ["GFAP"]},
            "microglia": {"label": "Microglia", "markers": ["IBA1"]},
        },
        "myelin_params": {"min_size": 60},
    }
    if scenario == "lamp2_local":
        config["colormaps"]["LAMP2"] = (0, 255, 255)
        config["morphology_params"]["lamp2_params"] = {
            "sigma": 1.0,
            "min_distance": 6,
            "min_size": 8,
            "std_dev_multiplier": 2.5,
            "remove_saturated": False,
            "saturation_threshold": 2500,
            "saturated_min_size": 30,
        }
        config["morphology_params"]["fluorescence_params"]["bad_slice_max_components"] = 3
    if scenario == "cell_agnostic":
        config["hyperspec_params"] = {"cell_agnostic": True}
    return config


# ----------------------------------------------------------------------------- dataset


def make_dataset(root: str, scenario: str = "standard") -> str:
    """Write the synthetic dataset for ``scenario`` under ``root``; return the config path."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    rng = np.random.default_rng(7)
    data_dir = os.path.join(root, "data")
    os.makedirs(data_dir, exist_ok=True)

    channel_map = dict(BASE_CHANNELS)
    if scenario == "lamp2_local":
        channel_map["LAMP2"] = 4
    markers_by_channel = sorted(channel_map, key=channel_map.get)

    # Reference: smooth illumination profile on the CARS channel.
    yy, xx = np.mgrid[0:REFERENCE_SIZE, 0:REFERENCE_SIZE]
    illumination = 900.0 + 300.0 * np.exp(-((yy - 80.0) ** 2 + (xx - 85.0) ** 2) / (2 * 60.0**2))
    ref = np.zeros((1, 3, 1, REFERENCE_SIZE, REFERENCE_SIZE))
    ref[0, CARS_CHANNEL, 0] = illumination + rng.normal(0, 8.0, illumination.shape)
    write_nd2(os.path.join(data_dir, "Reference.nd2"), ref, PIXEL_MICRONS)

    layouts = [_layout(p) for p in range(N_POSITIONS)]
    n_lamp2 = 5 if scenario == "lamp2_local" else 0

    for label in ("Microglia", "Astrocytes"):
        cars = np.zeros((N_POSITIONS, 3, N_Z, SIZE, SIZE))
        fluor = np.zeros((N_POSITIONS, len(channel_map), N_Z, SIZE, SIZE))
        for p, layout in enumerate(layouts):
            for z in range(N_Z):
                cars[p, CARS_CHANNEL, z] = _cars_image(layout, z, rng)
                cars[p, 0, z] = 100.0 + _noise(rng, 5.0)
                cars[p, 1, z] = 100.0 + _noise(rng, 5.0)
                for marker in markers_by_channel:
                    fluor[p, channel_map[marker], z] = _fluorescence_image(
                        layout, marker, z, rng, n_lamp2=n_lamp2
                    )
        marker_tokens = "_".join(markers_by_channel)
        write_nd2(
            os.path.join(data_dir, f"AD44_100X_{marker_tokens}_Stacks{label}1.nd2"),
            fluor,
            PIXEL_MICRONS,
        )
        write_nd2(
            os.path.join(data_dir, f"AD44_100X_CARS2850_Stacks{label}1.nd2"), cars, PIXEL_MICRONS
        )

    # Hyperspectral series: 32 single-plane files imaged at stage position 1.
    droplet_w, myelin_w = _spectrum_weights()
    series_names = ["AD44_MicrogliaSpectrum"]
    if scenario == "lamp2_local":
        series_names.append("AD44_AstrocyteSpectrum")
    layout = layouts[1]
    for series in series_names:
        folder = os.path.join(data_dir, series)
        os.makedirs(folder, exist_ok=True)
        for i in range(N_WAVENUMBERS):
            img = 220.0 + _noise(rng, 12.0)
            for offset, slope, hw in layout["stripes"]:
                img += 160.0 * myelin_w[i] * _stripe(offset, slope, hw)
            for cy, cx, s in layout["droplets"]:
                img += 1300.0 * droplet_w[i] * _blob(cy, cx, s)
            if i == 13:
                img[40:44, 40:44] = 0.0  # a dropout patch, as in some real frames
            frames = np.zeros((1, 3, 1, SIZE, SIZE))
            frames[0, CARS_CHANNEL, 0] = img
            write_nd2(
                os.path.join(folder, f"AD44_100X_CARS2850_Spectrum{i + 1:02d}.nd2"),
                frames,
                PIXEL_MICRONS,
            )

    config = _config(data_dir, scenario, channel_map)
    config_path = os.path.join(root, f"config_{scenario}.py")
    with open(config_path, "w", encoding="utf-8") as fh:
        fh.write(f"# Synthetic test config ({scenario}); written by tests/synthetic_data.py\n")
        fh.write("config = " + pprint.pformat(config, width=100, sort_dicts=False) + "\n")
    return config_path
