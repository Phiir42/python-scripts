"""Per-cell quantification of lipid droplets and lipofuscin in fluorescence/CARS ND2 pairs.

`process_nd2_pair` segments each stage position in 3-D: CARS droplets, myelin,
autofluorescent granules and optional LAMP2 are detected slice by slice on the
z-stack, droplets and granules are sorted into pure lipid, lipid with
lipofuscin and pure lipofuscin, and each cell marker's 3-D cell mask is used to
measure the objects inside every cell (`analyze_3way_intracellular_objects`).
Maximum projections are used only for figures and saved composites.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from nd2reader import ND2Reader
from skimage import measure

from .config_utils import resolve_marker_name
from .constants import CARS_CH, LOG_LEVEL, VERBOSE
from .imaging import composite_fluorescence, get_corrected_cars_stack, get_fluorescence_stack
from .io_utils import ensure_subdirectory, save_composite_images
from .segmentation import (
    assess_low_feature,
    colocalize_objects_3d,
    find_foci,
    process_fluorescence_channel,
    process_fluorescence_stack,
)
from .visualize import debug_display_3way_segmentation, debug_display_dapi

logger = logging.getLogger(__name__)
logger.setLevel(LOG_LEVEL)

Results = list[MutableMapping[str, object]]
Summary = list[MutableMapping[str, object]]


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #


def _get_pixel_size_microns(nd2: ND2Reader) -> float:
    """Extract a scalar pixel size in microns from ND2 metadata, with validation."""
    meta = getattr(nd2, "metadata", None)
    if not isinstance(meta, dict) or "pixel_microns" not in meta:
        raise ValueError("ND2 metadata missing 'pixel_microns'.")
    try:
        px = float(meta["pixel_microns"])
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"Unusable 'pixel_microns' value in ND2 metadata: {meta['pixel_microns']!r}"
        ) from exc
    if px <= 0:
        raise ValueError(f"Non-positive pixel size in microns: {px}")
    return px


def max_project_fluorescence(
    nd2obj: ND2Reader,
    ch_index: int,
    position: int,
    fluoro_params: Mapping[str, object],
) -> np.ndarray:
    """
    Max-project a fluorescence channel at a given stage position (v index).

    Applies an optional Gaussian blur on each z-slice before the max projection.

    Parameters
    ----------
    nd2obj
        Open ND2Reader instance configured for iteration by positions.
    ch_index
        Channel index to read.
    position
        Stage position index (v).
    fluoro_params
        Dict-like with optional key 'gaussian_sigma' (float).

    Returns
    -------
    np.ndarray
        2D float array (H, W) of the max-projected fluorescence.
    """
    from skimage.filters import gaussian

    total_z = nd2obj.sizes.get("z", 1)
    gaussian_sigma = float(fluoro_params.get("gaussian_sigma", 0.0) or 0.0)
    slices: list[np.ndarray] = []

    for z_slice in range(total_z):
        raw = nd2obj.get_frame_2D(v=position, c=ch_index, z=z_slice)
        raw = np.nan_to_num(raw)
        if gaussian_sigma > 0:
            raw = gaussian(raw, sigma=gaussian_sigma, preserve_range=True)
        slices.append(raw)

    return np.max(np.stack(slices, axis=0), axis=0)


@dataclass
class _CategoryMeasurement:
    """Objects of one category inside one cell, and their totals."""

    objects: list[dict[str, object]] = field(default_factory=list)
    count: int = 0
    area_um2: float = 0.0
    voxels: int = 0
    lamp2_count: int = 0


def _measure_category(
    feature_type: str,
    labels_in_cell: np.ndarray,
    intensity_stack: np.ndarray,
    lamp2_mask_3d: np.ndarray | None,
    pixel_size_microns: float,
) -> _CategoryMeasurement:
    """
    Measure every labeled object of one category inside one cell.

    ``feature_size_um2`` and the summed ``area_um2`` are voxel counts times the
    pixel area. They are kept under these names for compatibility with earlier
    2-D results.
    """
    measured = _CategoryMeasurement()
    for region in measure.regionprops(labels_in_cell, intensity_image=intensity_stack):
        voxels = int(region.area)  # in 3-D, regionprops "area" is the voxel count
        area_um2 = float(voxels) * (pixel_size_microns**2)
        lamp2_hit = _overlaps_mask(region.coords, lamp2_mask_3d)
        measured.count += 1
        measured.area_um2 += area_um2
        measured.voxels += voxels
        if lamp2_hit:
            measured.lamp2_count += 1
        measured.objects.append(
            {
                "feature_type": feature_type,
                "feature_size_pixels": voxels,
                "feature_size_um2": area_um2,
                "feature_intensity": float(region.mean_intensity),
                "lamp2_colocalized": lamp2_hit,
            }
        )
    return measured


def _overlaps_mask(coords_3d: np.ndarray, mask_3d: np.ndarray | None) -> bool:
    """True if any (z, y, x) coordinate falls inside ``mask_3d``; False if there is no mask."""
    if mask_3d is None:
        return False
    zz, yy, xx = coords_3d[:, 0], coords_3d[:, 1], coords_3d[:, 2]
    return bool(np.any(mask_3d[zz, yy, xx]))


def analyze_3way_intracellular_objects(
    labeled_pure_lipid_3d: np.ndarray,
    labeled_lipo_lipid_3d: np.ndarray,
    labeled_pure_lipo_3d: np.ndarray,
    cell_mask_3d: np.ndarray,
    cars_stack: np.ndarray,
    auto_stack: np.ndarray | None,
    file_name: str,
    z_stack: int,
    pixel_size_microns: float,
    lamp2_mask_3d: np.ndarray | None = None,
) -> tuple[Results, Summary]:
    """
    Quantify pure lipid, lipid+lipofuscin, and pure lipofuscin objects per cell.

    For each cell region:
      - counts/volumes of objects per category,
      - mean intensity per object (CARS for lipid-containing, autofluorescence
        for pure lipofuscin),
      - optional LAMP2 colocalization counts,
      - per-cell percentages (volume / cell volume).

    Returns both per-object records ('results') and per-cell summaries ('summary').
    """
    # Label cells directly in 3-D.
    if cell_mask_3d.ndim != 3:
        raise ValueError(f"cell_mask_3d must be (Z,H,W), got {cell_mask_3d.shape}")
    labeled_cells_3d = measure.label(cell_mask_3d.astype(bool, copy=False), connectivity=1)

    results: Results = []
    summary: Summary = []

    for cell in measure.regionprops(labeled_cells_3d):
        cell_id = int(cell.label)
        # 3-D mask and counts
        cell_mask_region_3d = labeled_cells_3d == cell_id
        # Legacy 2-D "area" fields via MIP (kept for backward compatibility):
        cell_area_px = int(np.max(cell_mask_region_3d, axis=0).sum())
        cell_area_um2 = float(cell_area_px) * (pixel_size_microns**2)
        # True 3-D cell volume in voxels (new, used for volume percentages):
        cell_volume_voxels = int(cell_mask_region_3d.sum())

        # Intracellular objects of each category. Pure lipofuscin is measured on the
        # autofluorescence stack when there is one; the lipid categories on CARS.
        if auto_stack is None:
            logger.debug("No autofluorescence stack provided for intensity stats.")
        pure_lipid = _measure_category(
            "pure_lipid",
            labeled_pure_lipid_3d * cell_mask_region_3d,
            cars_stack,
            lamp2_mask_3d,
            pixel_size_microns,
        )
        lipid_lipo = _measure_category(
            "lipid_lipofuscin",
            labeled_lipo_lipid_3d * cell_mask_region_3d,
            cars_stack,
            lamp2_mask_3d,
            pixel_size_microns,
        )
        pure_lipo = _measure_category(
            "pure_lipofuscin",
            labeled_pure_lipo_3d * cell_mask_region_3d,
            auto_stack if auto_stack is not None else cars_stack,
            lamp2_mask_3d,
            pixel_size_microns,
        )

        cell_fields = {
            "file_name": file_name,
            "z_stack": z_stack,
            "cell_id": cell_id,
            "cell_area": cell_area_px,
            "cell_area_um2": cell_area_um2,
        }
        for category in (pure_lipid, lipid_lipo, pure_lipo):
            for obj in category.objects:
                results.append({**cell_fields, **obj})

        def _pct_vox(vox: int) -> float:
            return 100.0 * float(vox) / float(cell_volume_voxels) if cell_volume_voxels > 0 else 0.0

        summary.append(
            {
                **cell_fields,
                "cell_volume_voxels": cell_volume_voxels,
                "pure_lipid_count": pure_lipid.count,
                "pure_lipid_area_um2": pure_lipid.area_um2,
                "pure_lipid_voxels": pure_lipid.voxels,
                "pure_lipid_percentage": _pct_vox(pure_lipid.voxels),
                "lipid_lipofuscin_count": lipid_lipo.count,
                "lipid_lipofuscin_area_um2": lipid_lipo.area_um2,
                "lipid_lipofuscin_voxels": lipid_lipo.voxels,
                "lipid_lipofuscin_percentage": _pct_vox(lipid_lipo.voxels),
                "lipofuscin_count": pure_lipo.count,
                "lipofuscin_area_um2": pure_lipo.area_um2,
                "lipofuscin_voxels": pure_lipo.voxels,
                "lipofuscin_percentage": _pct_vox(pure_lipo.voxels),
                "pure_lipid_lamp2_count": pure_lipid.lamp2_count,
                "lipid_lipofuscin_lamp2_count": lipid_lipo.lamp2_count,
                "lipofuscin_lamp2_count": pure_lipo.lamp2_count,
            }
        )
    return results, summary


# --------------------------------------------------------------------------- #
# Main ND2 pair processing
# --------------------------------------------------------------------------- #


def process_nd2_pair(
    fluorescence_path: str,
    cars_path: str,
    reference_image: np.ndarray,
    config: Mapping[str, object],
) -> tuple[Results, Summary]:
    """
    Process a fluorescence/CARS ND2 pair and return (results, summary).

    For each stage position:

    - Correct every CARS z-slice (east-shadows filter, then division by the
      reference image) and segment, slice by slice, CARS droplets, myelin,
      autofluorescent granules and, if present, LAMP2.
    - Sort droplets and granules in 3-D into pure lipid, lipid with lipofuscin and
      pure lipofuscin (`segmentation.colocalize_objects_3d`).
    - Build a 3-D cell mask for each cell marker chosen for this file and measure
      the objects inside each cell (`analyze_3way_intracellular_objects`).
    - Save overlay and composite images; show preview plots when VERBOSE is True.

    Returns empty lists if the fluorescence filename contains none of the
    configured fluorescence markers.
    """
    if _first_marker_in_name(fluorescence_path, config) is None:
        logger.warning("No recognized marker in %s", fluorescence_path)
        return [], []
    chosen_cell_markers = _cell_markers_for_file(fluorescence_path, config)

    all_positions_results: Results = []
    all_positions_summary: Summary = []

    with ND2Reader(fluorescence_path) as fluoro_nd2, ND2Reader(cars_path) as cars_nd2:
        fluoro_nd2.iter_axes = "v"
        cars_nd2.iter_axes = "v"
        pixel_size_microns = _get_pixel_size_microns(fluoro_nd2)

        for pos in range(fluoro_nd2.sizes["v"]):
            fluoro_nd2.default_coords["v"] = pos
            cars_nd2.default_coords["v"] = pos
            pos_results, pos_summary = _process_position(
                fluoro_nd2,
                cars_nd2,
                pos,
                fluorescence_path,
                chosen_cell_markers,
                reference_image,
                pixel_size_microns,
                config,
            )
            all_positions_results.extend(pos_results)
            all_positions_summary.extend(pos_summary)

    return all_positions_results, all_positions_summary


def _first_marker_in_name(fluorescence_path: str, config: Mapping[str, object]) -> str | None:
    """Return the first configured fluorescence marker found in the file name, if any."""
    for test_marker in config["file_keywords"]["fluorescence_markers"]:  # type: ignore[index]
        if test_marker in os.path.basename(fluorescence_path):
            return test_marker
    return None


def _cell_markers_for_file(fluorescence_path: str, config: Mapping[str, object]) -> list[str]:
    """
    Choose the cell markers to segment for this file.

    The label after "Stacks" in the file key (for example "Microglia" in
    "...StacksMicroglia1") is looked up in ``config["cell_marker_map"]``; files
    with no label, or a label not in the map, use ``config["cell_markers"]``.
    """
    # Use the pairing key if the name parses; otherwise the plain file name.
    try:
        from .filepairing import get_file_key

        file_key = get_file_key(os.path.basename(fluorescence_path), config)
    except Exception:
        file_key = os.path.basename(fluorescence_path)

    m = re.search(r"Stacks([A-Za-z]+)", file_key)
    stacks_label = m.group(1) if m else ""
    cell_marker_map = config.get("cell_marker_map", {})  # type: ignore[assignment]
    chosen_cell_markers = cell_marker_map.get(  # type: ignore[call-arg]
        stacks_label,
        config.get("cell_markers", []),  # type: ignore[arg-type]
    )
    logger.info(
        "%s marker set for '%s': %s",
        "Using custom" if stacks_label in cell_marker_map else "Using default",
        stacks_label,
        chosen_cell_markers,
    )
    return chosen_cell_markers


def _process_position(
    fluoro_nd2: ND2Reader,
    cars_nd2: ND2Reader,
    pos: int,
    fluorescence_path: str,
    chosen_cell_markers: list[str],
    reference_image: np.ndarray,
    pixel_size_microns: float,
    config: Mapping[str, object],
) -> tuple[Results, Summary]:
    """Segment and measure one stage position (``pos``, 0-based) of an ND2 pair."""
    morphology = config["morphology_params"]  # type: ignore[index]
    foci_params = morphology["foci_params"]
    channel_map = config["channel_map"]  # type: ignore[index]
    data_dir = config["paths"]["data_directory"]  # type: ignore[index]
    file_identifier = os.path.splitext(os.path.basename(fluorescence_path))[0]
    file_stub = file_identifier + f"_pos{pos + 1}"

    # DAPI nuclei (optional), segmented on the 2-D maximum projection
    dapi_ch_idx = channel_map.get("DAPI", None)
    if dapi_ch_idx is not None:
        dapi_slice = max_project_fluorescence(
            fluoro_nd2, int(dapi_ch_idx), pos, morphology["nuclei_params"]
        )
        dapi_mask = process_fluorescence_channel(
            dapi_slice, **morphology["nuclei_params"], debug=VERBOSE
        )
        if VERBOSE:
            debug_display_dapi(dapi_slice, dapi_mask, pos)
    else:
        dapi_mask = None

    # Corrected CARS stack (Z, H, W) and its maximum projection for displays
    corrected_cars_stack = get_corrected_cars_stack(
        cars_nd2, CARS_CH, pos, reference_image, foci_params
    )
    corrected_cars_slice = corrected_cars_stack.max(axis=0)

    composite_fluor = _cell_marker_preview(
        fluoro_nd2, pos, chosen_cell_markers, corrected_cars_slice.shape, config
    )
    if VERBOSE:
        _show_preview(composite_fluor, corrected_cars_slice, pos)

    # Per-slice masks stacked into (Z, H, W) boolean arrays
    myelin_3d = _detect_myelin_3d(corrected_cars_stack, foci_params)
    cars_foci_mask_3d = _find_foci_per_slice(corrected_cars_stack, foci_params)

    auto_ch_idx = channel_map.get("Autofluorescence")
    auto_stack: np.ndarray | None = None
    auto_slice: np.ndarray | None = None  # maximum projection, for displays only
    auto_mask_3d = np.zeros_like(corrected_cars_stack, dtype=bool)
    if auto_ch_idx is not None:
        auto_stack = get_fluorescence_stack(
            fluoro_nd2, int(auto_ch_idx), pos, morphology["autofluorescence_params"]
        )
        auto_slice = auto_stack.max(axis=0)
        auto_mask_3d = _find_foci_per_slice(auto_stack, morphology["autofluorescence_params"])

    lamp2_mask_3d = _detect_lamp2_3d(fluoro_nd2, pos, channel_map, morphology)

    # Sort droplets and granules into the three categories (3-D objects)
    min_overlap = int(foci_params.get("min_size", 20))
    labeled_pure_lipid_3d, labeled_lipo_lipid_3d, labeled_pure_lipo_3d = colocalize_objects_3d(
        cars_foci_mask_3d,
        auto_mask_3d,
        min_overlap=min_overlap,
    )
    pure_lipid_3d = labeled_pure_lipid_3d > 0
    lipid_lipofuscin_3d = labeled_lipo_lipid_3d > 0
    pure_lipofuscin_3d = labeled_pure_lipo_3d > 0

    # Myelin excludes every droplet and granule voxel; reported as % of all voxels
    other_features_3d = pure_lipid_3d | lipid_lipofuscin_3d | pure_lipofuscin_3d
    myelin_3d_refined = myelin_3d & (~other_features_3d)
    myelin_vol_frac = (
        float(myelin_3d_refined.sum()) / float(myelin_3d_refined.size)
        if myelin_3d_refined.size
        else 0.0
    )
    myelin_pct = 100.0 * myelin_vol_frac

    # Maximum projections for the debug figures
    pure_lipid_mask = pure_lipid_3d.max(axis=0)
    lipid_lipofuscin_mask = lipid_lipofuscin_3d.max(axis=0)
    pure_lipofuscin_mask = pure_lipofuscin_3d.max(axis=0)
    myelin_mask_refined = myelin_3d_refined.max(axis=0)
    cars_foci_mask = cars_foci_mask_3d.max(axis=0)

    pos_results: Results = []
    pos_summary: Summary = []
    for cm in chosen_cell_markers:
        try:
            cm_key = resolve_marker_name(cm, config)
        except KeyError:
            continue
        cm_channel_idx = channel_map.get(cm_key, None)
        if cm_channel_idx is None:
            continue

        cm_mask_3d = _cell_mask_3d(fluoro_nd2, int(cm_channel_idx), pos, cm_key, config)
        cm_mask = cm_mask_3d.max(axis=0)

        debug_display_3way_segmentation(
            pure_lipid_mask,
            lipid_lipofuscin_mask,
            pure_lipofuscin_mask,
            cm_mask,
            auto_image=auto_slice,
            cars_image=corrected_cars_slice,
            pos_index=pos,
            title_suffix=f"[{cm_key}]",
            myelin_mask=myelin_mask_refined,
            base_data_dir=data_dir,
            file_identifier=file_identifier,
            show_plots=VERBOSE,
        )

        marker_results, marker_summary = analyze_3way_intracellular_objects(
            labeled_pure_lipid_3d,
            labeled_lipo_lipid_3d,
            labeled_pure_lipo_3d,
            cm_mask_3d,
            corrected_cars_stack,
            auto_stack,
            file_name=os.path.basename(fluorescence_path),
            z_stack=pos + 1,
            pixel_size_microns=pixel_size_microns,
            lamp2_mask_3d=lamp2_mask_3d,
        )
        for r_item in marker_results:
            r_item["cell_marker"] = cm_key
        for s_item in marker_summary:
            s_item["cell_marker"] = cm_key
            s_item["myelination_percentage"] = myelin_pct
        pos_results.extend(marker_results)
        pos_summary.extend(marker_summary)

        if VERBOSE:
            _show_mask_overlays(cm_mask, cars_foci_mask, cm_key, pos)

        if dapi_mask is not None:
            images_dir = ensure_subdirectory(data_dir, "Images")
            out_overlay_path = os.path.join(images_dir, f"{file_stub}_DAPI_{cm_key}.png")
            from .visualize import save_dapi_marker_overlay

            save_dapi_marker_overlay(dapi_mask, cm_mask, cm_key, out_overlay_path, config=config)

    # Composite of all fluorescence channels with the corrected CARS projection
    fluor_images_for_composite: dict[str, np.ndarray] = {}
    for marker_name, ch_idx in channel_map.items():
        if ch_idx is None:
            continue
        fluor_images_for_composite[str(marker_name)] = _max_project_raw(
            fluoro_nd2, int(ch_idx), pos
        )
    save_composite_images(
        fluor_images_for_composite, corrected_cars_slice, config, data_dir, file_stub
    )

    return pos_results, pos_summary


def _max_project_raw(nd2obj: ND2Reader, ch_index: int, position: int) -> np.ndarray:
    """Maximum projection over z of one channel, without blurring (NaN set to 0)."""
    z_stack_fl = [
        np.nan_to_num(nd2obj.get_frame_2D(v=position, c=ch_index, z=z_idx))
        for z_idx in range(nd2obj.sizes.get("z", 1))
    ]
    return np.max(np.stack(z_stack_fl, axis=0), axis=0)


def _find_foci_per_slice(stack: np.ndarray, params: Mapping[str, object]) -> np.ndarray:
    """Run `find_foci` on each z-slice and stack the masks into a (Z, H, W) bool array."""
    masks = [find_foci(stack[z], **params).astype(bool, copy=False) for z in range(stack.shape[0])]  # type: ignore[arg-type]
    return np.stack(masks, axis=0)


def _detect_myelin_3d(
    corrected_cars_stack: np.ndarray, foci_params: Mapping[str, object]
) -> np.ndarray:
    """
    Myelin mask (Z, H, W) from the corrected CARS stack, segmented slice by slice.

    Each slice is first rated by `assess_low_feature`; slices with little
    structure get a stricter threshold (2.4 standard deviations instead of 1.2).
    If detection fails, an empty mask is returned and the error is logged.
    """
    sat_thresh = float(foci_params["saturation_threshold"])  # type: ignore[index]
    sat_min = int(foci_params["saturated_min_size"])  # type: ignore[index]
    try:
        myelin_masks_z: list[np.ndarray] = []
        for z in range(corrected_cars_stack.shape[0]):
            z_img = corrected_cars_stack[z]
            low_feat, _metrics = assess_low_feature(
                z_img,
                sigma=1.0,
                remove_saturated=True,
                sat_thresh=sat_thresh,
                sat_min=sat_min,
                edge_min_frac=0.16,
                lap_var_thresh=4.8e-3,
                snr_thresh=0.285,
                debug=VERBOSE,
            )
            mask_z = find_foci(
                z_img,
                sigma=1.0,
                min_distance=8,
                min_size=300,
                std_dev_multiplier=2.4 if low_feat else 1.2,
                remove_saturated=True,
                saturation_threshold=sat_thresh,
                saturated_min_size=sat_min,
                separate_objects=False,
                morph_op="closing",
                morph_radius=2,
                debug=False,
            )
            myelin_masks_z.append(mask_z.astype(bool, copy=False))
        return np.stack(myelin_masks_z, axis=0)
    except Exception:
        logger.exception("Per-slice myelin detection failed; continuing with empty 3-D mask.")
        return np.zeros_like(corrected_cars_stack, dtype=bool)


def _detect_lamp2_3d(
    fluoro_nd2: ND2Reader,
    pos: int,
    channel_map: Mapping[str, object],
    morphology: Mapping[str, object],
) -> np.ndarray | None:
    """
    LAMP2 mask (Z, H, W), or None if there is no LAMP2 channel or detection fails.

    Uses ``morphology_params["lamp2_params"]`` if set, otherwise the
    autofluorescence parameters, and dilates each slice's mask by one pixel.
    """
    lamp2_ch_idx = channel_map.get("LAMP2", None)
    if lamp2_ch_idx is None:
        return None
    try:
        from skimage.morphology import dilation, disk

        lamp2_stack = get_fluorescence_stack(
            fluoro_nd2, int(lamp2_ch_idx), pos, morphology["fluorescence_params"]
        )
        lamp2_params = morphology.get("lamp2_params", morphology["autofluorescence_params"])
        lamp2_masks_z: list[np.ndarray] = []
        for z in range(lamp2_stack.shape[0]):
            lz = find_foci(lamp2_stack[z], **lamp2_params)
            lz = dilation(lz, disk(1))  # 2-D dilation of each slice
            lamp2_masks_z.append(lz.astype(bool, copy=False))
        return np.stack(lamp2_masks_z, axis=0)
    except Exception:
        logger.exception("LAMP2 detection failed; continuing without it.")
        return None


def _cell_mask_3d(
    fluoro_nd2: ND2Reader,
    channel_idx: int,
    pos: int,
    marker: str,
    config: Mapping[str, object],
) -> np.ndarray:
    """
    3-D cell mask (Z, H, W) for one cell marker, thresholded slice by slice.

    The threshold method and offset come from ``config["marker_thresholds"][marker]``
    and default to those in ``fluorescence_params``.
    """
    fluorescence_params = config["morphology_params"]["fluorescence_params"]  # type: ignore[index]
    cm_stack = get_fluorescence_stack(fluoro_nd2, channel_idx, pos, fluorescence_params)

    cm_thresholds = config.get("marker_thresholds", {}).get(marker, {})  # type: ignore[union-attr]
    threshold_method = cm_thresholds.get(
        "threshold_method", fluorescence_params.get("threshold_method", "otsu")
    )
    offset_val = cm_thresholds.get("offset", fluorescence_params.get("offset", 1.0))

    return process_fluorescence_stack(
        cm_stack,
        cell_size=fluorescence_params["cell_size"],
        min_size=fluorescence_params["min_size"],
        closing_radius=fluorescence_params["closing_radius"],
        gaussian_sigma=fluorescence_params["gaussian_sigma"],
        fill_holes=fluorescence_params["fill_holes"],
        threshold_method=threshold_method,
        offset=offset_val,
        exclude_dark_regions=fluorescence_params.get("exclude_dark_regions", True),
        dark_threshold=fluorescence_params.get("dark_threshold", 50),
        min_hole_size=fluorescence_params.get("min_hole_size", 20_000),
        min_voxels_3d=10000,
        debug=False,
        # Optional fallbacks for badly segmented slices; off when the keys are absent.
        bad_slice_frac_threshold=fluorescence_params.get("bad_slice_frac_threshold"),
        bad_slice_max_components=fluorescence_params.get("bad_slice_max_components"),
        bad_slice_use_mip_if_fraction_over=fluorescence_params.get(
            "bad_slice_use_mip_if_fraction_over"
        ),
        clip_to_mip_mask=bool(fluorescence_params.get("clip_to_mip_mask", False)),
    )


# --------------------------------------------------------------------------- #
# Preview plots (shown only when VERBOSE is True)
# --------------------------------------------------------------------------- #


def _cell_marker_preview(
    fluoro_nd2: ND2Reader,
    pos: int,
    chosen_cell_markers: list[str],
    shape: tuple[int, ...],
    config: Mapping[str, object],
) -> np.ndarray:
    """RGB composite of the chosen cell markers' maximum projections (black if none)."""
    fluor_images_for_display: dict[str, np.ndarray] = {}
    for cm in chosen_cell_markers:
        try:
            cm_key = resolve_marker_name(cm, config)
        except KeyError:
            continue
        ch_idx = config["channel_map"].get(cm_key)  # type: ignore[index]
        if ch_idx is None:
            continue
        img = _max_project_raw(fluoro_nd2, int(ch_idx), pos)
        if img.shape == shape:
            fluor_images_for_display[cm_key] = img
    if fluor_images_for_display:
        return composite_fluorescence(fluor_images_for_display, config)
    h, w = shape
    return np.zeros((h, w, 3), dtype=np.uint8)


def _show_preview(composite_fluor: np.ndarray, cars_mip: np.ndarray, pos: int) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(composite_fluor)
    axs[0].set_title(f"Max Projected Fluorescence Overlay (pos={pos + 1})")
    axs[0].axis("off")
    axs[1].imshow(cars_mip, cmap="gray")
    axs[1].set_title(f"Max Projected CARS (pos={pos + 1})")
    axs[1].axis("off")
    plt.show()
    plt.close(fig)


def _rgb_mask(bin_mask: np.ndarray, rgb_color: Iterable[int]) -> np.ndarray:
    rgb = np.zeros((*bin_mask.shape, 3), dtype=np.uint8)
    for i_col, val in enumerate(rgb_color):
        rgb[..., i_col] = bin_mask * int(val)
    return rgb


def _show_mask_overlays(
    cell_mask: np.ndarray, cars_foci_mask: np.ndarray, cm_key: str, pos: int
) -> None:
    """Show the cell mask (green), CARS droplet mask (yellow) and their overlay."""
    cell_rgb_mask = _rgb_mask(cell_mask, [0, 255, 0])
    cars_rgb_mask = _rgb_mask(cars_foci_mask, [255, 255, 0])
    overlay_rgb_mask = np.clip(0.5 * cell_rgb_mask + 0.5 * cars_rgb_mask, 0, 255).astype(np.uint8)

    fig_mask, axs_mask = plt.subplots(1, 3, figsize=(18, 6))
    axs_mask[0].imshow(cell_rgb_mask)
    axs_mask[0].set_title(f"{cm_key} Cell Mask (pos={pos + 1})")
    axs_mask[0].axis("off")
    axs_mask[1].imshow(cars_rgb_mask)
    axs_mask[1].set_title(f"CARS Mask (pos={pos + 1})")
    axs_mask[1].axis("off")
    axs_mask[2].imshow(overlay_rgb_mask)
    axs_mask[2].set_title(f"Overlay (pos={pos + 1}) [{cm_key}]")
    axs_mask[2].axis("off")
    plt.show()
    plt.close(fig_mask)
