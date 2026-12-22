"""Run the randomized-mask control on the paper's own 100x fields.

It builds the CARS, AF and cell masks with the same lipid_analysis functions and
config values as analysis.process_nd2_pair (commit 14669ba), then calls
mask_null.null_test_field for every field and cell marker. It reads the ND2 files
and writes only to --out; it does not touch the data folders or the
analysis_results.xlsx files.

Example (PowerShell, from this folder; the lipid_analysis environment):
  python run_mask_null.py --code "D:\\OneDrive - Stanford\\Research Documents\\Python Scripts" `
      --configs "D:\\OneDrive - Stanford\\Research Documents\\Python Scripts\\config_files\\config_AD*.py" `
      --out mask_null_results --n-iter 200
Add the control configs to --configs (several patterns allowed). A first test:
  --max-pairs 2 --n-iter 20

Outputs in --out:
  fields.csv   one row per field (position) and cell marker, both nulls
  summary.csv  totals per config and marker, and per marker over all configs,
               with null counts summed iteration by iteration
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mask_null as mn  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, help="Folder that contains the lipid_analysis package.")
    ap.add_argument("--configs", nargs="+", required=True, help="Config files or glob patterns.")
    ap.add_argument("--root", default=None, help="Same as lipid_analysis --root (path prefix override).")
    ap.add_argument("--out", default="mask_null_results")
    ap.add_argument("--n-iter", type=int, default=200)
    ap.add_argument("--local-shift-um", type=float, default=2.0,
                    help="Largest in-plane move for the local null, in micrometres.")
    ap.add_argument("--max-pairs", type=int, default=None, help="Stop after this many file pairs per config (pilot).")
    return ap.parse_args()


def seed_for(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def field_masks(fluoro_nd2, cars_nd2, pos, reference_image, config, chosen_cell_markers, la):
    """Masks exactly as analysis.process_nd2_pair builds them for one position."""
    foci_params = config["morphology_params"]["foci_params"]
    fluorescence_params = config["morphology_params"]["fluorescence_params"]
    autofluorescence_params = config["morphology_params"]["autofluorescence_params"]

    cars_stack = la.imaging.get_corrected_cars_stack(cars_nd2, la.constants.CARS_CH, pos, reference_image, foci_params)
    cars_mask = np.stack([la.segmentation.find_foci(cars_stack[z], **foci_params).astype(bool)
                          for z in range(cars_stack.shape[0])], axis=0)

    auto_ch = config["channel_map"].get("Autofluorescence")
    af_mask = np.zeros_like(cars_stack, dtype=bool)
    if auto_ch is not None:
        auto_stack = la.imaging.get_fluorescence_stack(fluoro_nd2, int(auto_ch), pos, autofluorescence_params)
        af_mask = np.stack([la.segmentation.find_foci(auto_stack[z], **autofluorescence_params).astype(bool)
                            for z in range(auto_stack.shape[0])], axis=0)

    cell_masks = {}
    for cm in chosen_cell_markers:
        try:
            cm_key = la.config_utils.resolve_marker_name(cm, config)
        except KeyError:
            continue
        ch = config["channel_map"].get(cm_key)
        if ch is None:
            continue
        cm_stack = la.imaging.get_fluorescence_stack(fluoro_nd2, int(ch), pos, fluorescence_params)
        thr = config.get("marker_thresholds", {}).get(cm_key, {})
        fp = fluorescence_params
        cell_masks[cm_key] = la.segmentation.process_fluorescence_stack(
            cm_stack,
            cell_size=fp["cell_size"], min_size=fp["min_size"], closing_radius=fp["closing_radius"],
            gaussian_sigma=fp["gaussian_sigma"], fill_holes=fp["fill_holes"],
            threshold_method=thr.get("threshold_method", fp.get("threshold_method", "otsu")),
            offset=thr.get("offset", fp.get("offset", 1.0)),
            exclude_dark_regions=fp.get("exclude_dark_regions", True),
            dark_threshold=fp.get("dark_threshold", 50),
            min_hole_size=fp.get("min_hole_size", 20_000),
            min_voxels_3d=10000, debug=False,
            bad_slice_frac_threshold=fp.get("bad_slice_frac_threshold"),
            bad_slice_max_components=fp.get("bad_slice_max_components"),
            bad_slice_use_mip_if_fraction_over=fp.get("bad_slice_use_mip_if_fraction_over"),
            clip_to_mip_mask=bool(fp.get("clip_to_mip_mask", False)),
        )
    min_overlap = int(foci_params.get("min_size", 20))
    return cars_mask, af_mask, cell_masks, min_overlap


def main():
    args = parse_args()
    sys.path.insert(0, args.code)
    import re
    import lipid_analysis.constants as constants
    constants.VERBOSE = False
    import lipid_analysis as la_pkg  # noqa: F401
    import lipid_analysis.analysis as analysis
    import lipid_analysis.config_utils as config_utils
    import lipid_analysis.imaging as imaging
    import lipid_analysis.segmentation as segmentation
    from lipid_analysis.filepairing import find_nd2_files, get_file_key
    from lipid_analysis.path_utils import resolve_all_paths
    from lipid_analysis.reference import generate_reference_image
    from nd2reader import ND2Reader

    class LA:  # namespace for field_masks
        pass
    la = LA()
    la.constants, la.imaging, la.segmentation, la.config_utils = constants, imaging, segmentation, config_utils
    logging.basicConfig(level=logging.WARNING)

    cfgs = []
    for pat in args.configs:
        cfgs.extend(sorted(glob.glob(pat)) or [pat])
    os.makedirs(os.path.join(args.out, "reference"), exist_ok=True)

    rows, store = [], {}
    t0 = time.time()
    for cfg_path in cfgs:
        name = os.path.splitext(os.path.basename(cfg_path))[0].replace("config_", "")
        config = config_utils.load_config(cfg_path)
        if args.root:
            config = resolve_all_paths(config, args.root)
        analysis.config = config
        data_dir = config["paths"]["data_directory"]
        reference_image = generate_reference_image(
            os.path.join(data_dir, "Reference.nd2"),
            os.path.join(args.out, "reference", f"{name}_Reference.tif"),
            blur_radius_microns=2, target_shape=(2970, 2970), overlap=0.05,
        )
        pairs, _ = find_nd2_files(data_dir, config)
        for n_pair, (key, paths) in enumerate(pairs.items()):
            if args.max_pairs is not None and n_pair >= args.max_pairs:
                break
            fl_path, cars_path = paths["fluorescence"], paths["CARS"]
            try:
                file_key = get_file_key(os.path.basename(fl_path), config)
            except Exception:
                file_key = os.path.basename(fl_path)
            m = re.search(r"Stacks([A-Za-z]+)", file_key)
            label_ = m.group(1) if m else ""
            cmap = config.get("cell_marker_map", {})
            markers = cmap.get(label_, config.get("cell_markers", []))
            with ND2Reader(fl_path) as fl, ND2Reader(cars_path) as cr:
                fl.iter_axes = "v"
                cr.iter_axes = "v"
                px = analysis._get_pixel_size_microns(fl)
                local_px = max(1, int(round(args.local_shift_um / px)))
                for pos in range(fl.sizes["v"]):
                    fl.default_coords["v"] = pos
                    cr.default_coords["v"] = pos
                    cars_mask, af_mask, cells, mo = field_masks(fl, cr, pos, reference_image, config, markers, la)
                    for mk, cell_mask in cells.items():
                        base = dict(config=name, file=os.path.basename(fl_path), position=pos + 1,
                                    marker=mk, pixel_um=px, min_overlap=mo)
                        for kind, shift in (("cell", None), ("local", local_px)):
                            r = mn.null_test_field(cars_mask, af_mask, cell_mask, mo, n_iter=args.n_iter,
                                                   seed=seed_for(name, fl_path, pos, mk, kind), max_shift_px=shift)
                            s = mn.summarize(r.n_objects, r.n_lipidated, r.null_lipidated)
                            rows.append({**base, "null": kind, "unplaced_per_iter": r.n_unplaced / args.n_iter, **s})
                            for grp in ((name, mk, kind), ("ALL", mk, kind)):
                                acc = store.setdefault(grp, [0, 0, np.zeros(args.n_iter), 0])
                                acc[0] += r.n_objects
                                acc[1] += r.n_lipidated
                                acc[2] += r.null_lipidated
                                acc[3] += 1
            print(f"[{time.time() - t0:7.0f} s] {name}: {key}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "fields.csv"), index=False)

    summ = [{"config": g[0], "marker": g[1], "null": g[2], "n_fields": a[3], **mn.summarize(a[0], a[1], a[2])}
            for g, a in store.items()]
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "fields.csv"), index=False)
    pd.DataFrame(summ).sort_values(["config", "marker", "null"]).to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print("wrote", os.path.join(args.out, "summary.csv"))


if __name__ == "__main__":
    main()
