"""Randomized-mask control for the lipidated lipofuscin class (Reviewer 1, major 2).

Question: how many CARS objects would the class rule call lipidated lipofuscin
(CARS+/AF+) by chance, if CARS objects sat at random positions in the same cells
as the AF granules?

Method, per field and cell marker:
1. Label the CARS and AF masks in 3D exactly as segmentation.colocalize_objects_3d
   does (skimage label, connectivity=2) and classify every CARS object with the
   same rule (classify_cars below reproduces that function; test_mask_null.py
   checks that the two agree).
2. Assign each CARS object to the cell (cell mask labelled in 3D, connectivity=1,
   as analysis.analyze_3way_intracellular_objects does) that holds most of its
   voxels. Objects with less than half their voxels in any cell are extracellular;
   they stay where they are and are not counted.
3. Null: move every intracellular CARS object, shape and z-planes unchanged, to a
   random in-plane position where all its voxels lie inside the same cell and it
   does not touch another CARS object (26-neighbourhood, so objects keep their
   identity under the 3D labelling). AF objects and cell masks stay fixed. Then
   re-apply the class rule and count lipidated objects.
   An optional local variant limits each move to a few micrometres (max_shift_px).
4. Repeat n_iter times. An object that cannot be placed after max_tries draws
   stays at its true position; that makes the null count higher, so the control
   is conservative, and the count of such objects is reported.

The observed count is the real number of intracellular CARS objects classed
lipidated. The chance fraction is null mean / observed count: the share of the
lipidated objects that random placement would also produce.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label

# Defaults of segmentation.colocalize_objects_3d; min_overlap comes from the
# config's foci_params["min_size"] (35 in the AD configs), as in analysis.py.
AF_MULTI_MIN_COUNT = 3
AF_COVER_FRAC = 0.25
SIZE_RATIO_LOW = 0.5
SIZE_RATIO_HIGH = 2.0

_CUBE = np.ones((3, 3, 3), dtype=bool)


def object_coords(labels: np.ndarray) -> List[np.ndarray]:
    """Voxel coordinates (N, 3) of objects 1..max, as a list indexed by id - 1."""
    n = int(labels.max())
    if n == 0:
        return []
    idx = np.flatnonzero(labels)
    ids = labels.ravel()[idx]
    order = np.argsort(ids, kind="stable")
    idx, ids = idx[order], ids[order]
    zyx = np.stack(np.unravel_index(idx, labels.shape), axis=1).astype(np.int64)
    bounds = np.searchsorted(ids, np.arange(1, n + 2))
    return [zyx[bounds[i]:bounds[i + 1]] for i in range(n)]


def classify_cars(
    coords: List[np.ndarray],
    af_labels: np.ndarray,
    af_sizes: np.ndarray,
    min_overlap: int,
    af_multi_min_count: int = AF_MULTI_MIN_COUNT,
    af_cover_frac: float = AF_COVER_FRAC,
) -> np.ndarray:
    """Return a bool array: CARS object i (id i + 1) is lipidated lipofuscin.

    Same rule as segmentation.colocalize_objects_3d:
    pass 1, an AF object touched (overlap >= min_overlap) by >= 3 CARS objects, or
    whose overlapped voxels cover >= 25% of its volume, makes all those CARS
    objects lipidated; pass 2, any other CARS object is lipidated when its
    best-overlapping AF object (ties to the lower AF id) overlaps it by >=
    min_overlap voxels and has 0.5x to 2x its volume.
    """
    n = len(coords)
    lip = np.zeros(n, dtype=bool)
    if n == 0:
        return lip
    sizes = np.array([len(c) for c in coords], dtype=np.int64)
    allc = np.concatenate(coords, axis=0)
    cid = np.repeat(np.arange(n, dtype=np.int64), sizes)
    aid = af_labels[allc[:, 0], allc[:, 1], allc[:, 2]].astype(np.int64)
    keep = aid > 0
    if not np.any(keep):
        return lip
    cid, aid = cid[keep], aid[keep]
    base = int(af_labels.max()) + 1
    keys, ov = np.unique(cid * base + aid, return_counts=True)
    p_cid, p_aid = keys // base, keys % base

    # Pass 1: multi-pair rule, using pairs with overlap >= min_overlap.
    ge = ov >= int(min_overlap)
    if np.any(ge):
        g_cid, g_aid, g_ov = p_cid[ge], p_aid[ge], ov[ge]
        n_touch = np.bincount(g_aid, minlength=base)
        tot = np.bincount(g_aid, weights=g_ov, minlength=base)
        with np.errstate(divide="ignore", invalid="ignore"):
            cover = np.where(af_sizes > 0, tot / np.maximum(af_sizes, 1), 0.0)
        qual = (n_touch >= af_multi_min_count) | ((af_sizes > 0) & (cover >= af_cover_frac))
        qual[0] = False
        lip[g_cid[qual[g_aid]]] = True

    # Pass 2: best AF per CARS object (max overlap, ties to the lowest AF id).
    order = np.lexsort((p_aid, -ov, p_cid))
    s_cid, s_aid, s_ov = p_cid[order], p_aid[order], ov[order]
    first = np.ones(len(s_cid), dtype=bool)
    first[1:] = s_cid[1:] != s_cid[:-1]
    b_cid, b_aid, b_ov = s_cid[first], s_aid[first], s_ov[first]
    s_af = af_sizes[b_aid].astype(np.float64)
    s_c = sizes[b_cid].astype(np.float64)
    ok = (b_ov >= int(min_overlap)) & (s_af >= SIZE_RATIO_LOW * s_c) & (s_af <= SIZE_RATIO_HIGH * s_c)
    lip[b_cid[ok]] = True
    return lip


@dataclass
class FieldResult:
    n_objects: int            # intracellular CARS objects
    n_lipidated: int          # of those, classed lipidated (observed)
    null_lipidated: np.ndarray  # one count per iteration
    n_unplaced: int           # object placements that failed, summed over iterations


def _owner_cells(coords: List[np.ndarray], cell_labels: np.ndarray) -> np.ndarray:
    owner = np.zeros(len(coords), dtype=np.int64)
    for i, c in enumerate(coords):
        lab = cell_labels[c[:, 0], c[:, 1], c[:, 2]]
        lab = lab[lab > 0]
        if lab.size * 2 < len(c):
            continue
        vals, cnt = np.unique(lab, return_counts=True)
        owner[i] = int(vals[np.argmax(cnt)])
    return owner


def null_test_field(
    cars_mask_3d: np.ndarray,
    af_mask_3d: np.ndarray,
    cell_mask_3d: np.ndarray,
    min_overlap: int,
    n_iter: int = 200,
    seed: int = 0,
    max_tries: int = 200,
    max_shift_px: Optional[int] = None,
) -> FieldResult:
    """Observed and randomized lipidated counts for one field and one cell mask.

    max_shift_px=None places each object anywhere in its cell. A number limits the
    in-plane move to that many pixels in y and x, which keeps each object near its
    own part of the soma (for example around the nucleus). The local null tests
    whether the CARS-AF match is closer than the shared preference of both
    channels for the same region of the cell.
    """
    cars_labels = label(cars_mask_3d.astype(bool), connectivity=2)
    af_labels = label(af_mask_3d.astype(bool), connectivity=2)
    af_sizes = np.bincount(af_labels.ravel(), minlength=int(af_labels.max()) + 1).astype(np.float64)
    cell_labels = label(cell_mask_3d.astype(bool), connectivity=1)

    coords = object_coords(cars_labels)
    owner = _owner_cells(coords, cell_labels)
    intra = np.flatnonzero(owner > 0)
    lip_obs = classify_cars(coords, af_labels, af_sizes, min_overlap)
    n_obj = int(intra.size)
    n_lip = int(lip_obs[intra].sum())
    if n_obj == 0:
        return FieldResult(0, 0, np.zeros(n_iter, dtype=np.int64), 0)

    shape = cars_labels.shape
    # Bounding boxes of cells (in-plane) for drawing offsets.
    cell_slices = ndi.find_objects(cell_labels)
    # Dilated footprints (26-neighbourhood) of each moving object, relative coords.
    foot = {}
    for i in intra:
        c = coords[i]
        lo = c.min(axis=0)
        box = np.zeros(tuple(c.max(axis=0) - lo + 3), dtype=bool)
        box[tuple((c - lo + 1).T)] = True
        d = ndi.binary_dilation(box, structure=_CUBE)
        f = np.argwhere(d) + lo - 1
        foot[i] = f[(f[:, 0] >= 0) & (f[:, 0] < shape[0])]

    fixed = np.zeros(shape, dtype=bool)
    for i in np.flatnonzero(owner == 0):
        c = coords[i]
        fixed[c[:, 0], c[:, 1], c[:, 2]] = True

    rng = np.random.default_rng(seed)
    null = np.zeros(n_iter, dtype=np.int64)
    unplaced = 0
    H, W = shape[1], shape[2]
    for it in range(n_iter):
        occ = fixed.copy()
        new_coords = list(coords)
        for i in rng.permutation(intra):
            c = coords[i]
            cl = int(owner[i])
            sl = cell_slices[cl - 1]
            y0, y1 = sl[1].start, sl[1].stop - 1
            x0, x1 = sl[2].start, sl[2].stop - 1
            oy0, oy1 = c[:, 1].min(), c[:, 1].max()
            ox0, ox1 = c[:, 2].min(), c[:, 2].max()
            dy_lo, dy_hi = y0 - oy0, y1 - oy1
            dx_lo, dx_hi = x0 - ox0, x1 - ox1
            if max_shift_px is not None:
                m = int(max_shift_px)
                dy_lo, dy_hi = max(dy_lo, -m), min(dy_hi, m)
                dx_lo, dx_hi = max(dx_lo, -m), min(dx_hi, m)
            placed = False
            if dy_lo <= dy_hi and dx_lo <= dx_hi:
                f = foot[i]
                for _ in range(max_tries):
                    dy = int(rng.integers(dy_lo, dy_hi + 1))
                    dx = int(rng.integers(dx_lo, dx_hi + 1))
                    yy, xx = c[:, 1] + dy, c[:, 2] + dx
                    if not np.all(cell_labels[c[:, 0], yy, xx] == cl):
                        continue
                    fy, fx = f[:, 1] + dy, f[:, 2] + dx
                    inb = (fy >= 0) & (fy < H) & (fx >= 0) & (fx < W)
                    if np.any(occ[f[inb, 0], fy[inb], fx[inb]]):
                        continue
                    nc = c.copy()
                    nc[:, 1], nc[:, 2] = yy, xx
                    new_coords[i] = nc
                    occ[nc[:, 0], nc[:, 1], nc[:, 2]] = True
                    placed = True
                    break
            if not placed:
                unplaced += 1
                occ[c[:, 0], c[:, 1], c[:, 2]] = True
        lip = classify_cars(new_coords, af_labels, af_sizes, min_overlap)
        null[it] = int(lip[intra].sum())
    return FieldResult(n_obj, n_lip, null, unplaced)


def summarize(n_objects: int, n_lipidated: int, null: np.ndarray) -> dict:
    """One summary row from observed counts and per-iteration null counts."""
    null = np.asarray(null, dtype=np.float64)
    mean = float(null.mean()) if null.size else float("nan")
    return {
        "n_objects": int(n_objects),
        "observed_lipidated": int(n_lipidated),
        "observed_fraction": (n_lipidated / n_objects) if n_objects else float("nan"),
        "null_mean": mean,
        "null_p2.5": float(np.percentile(null, 2.5)) if null.size else float("nan"),
        "null_p97.5": float(np.percentile(null, 97.5)) if null.size else float("nan"),
        "null_fraction": (mean / n_objects) if n_objects else float("nan"),
        "chance_share_of_observed": (mean / n_lipidated) if n_lipidated else float("nan"),
        # One-sided permutation p value with the +1 correction.
        "p_value": float((np.sum(null >= n_lipidated) + 1) / (null.size + 1)) if null.size else float("nan"),
    }
