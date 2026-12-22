"""Checks for mask_null.py on synthetic fields.

Run: python test_mask_null.py <lipid_analysis package parent folder>
(the folder that contains lipid_analysis/, e.g. ../lipid_code_snapshot)

1. classify_cars gives the same lipidated objects as the paper's
   segmentation.colocalize_objects_3d on random 3D masks.
2. A field where CARS objects coincide with AF granules: the observed count is
   far above the null, p small.
3. A field where CARS objects are placed at random in the cells: the observed
   count lies inside the null range.
"""
import importlib
import os
import sys
import types

import numpy as np
from skimage.measure import label

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mask_null as mn  # noqa: E402


def load_original(pkg_parent):
    # Import only constants and segmentation, without the package __init__
    # (which needs nd2reader and matplotlib).
    pkg = types.ModuleType("lipid_analysis")
    pkg.__path__ = [os.path.join(pkg_parent, "lipid_analysis")]
    sys.modules["lipid_analysis"] = pkg
    return importlib.import_module("lipid_analysis.segmentation")


def blob(shape, center, r, z=(0, 3)):
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    m = (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= r * r
    out = np.zeros(shape, bool)
    out[z[0]:z[1]] = m[0] if m.ndim == 3 else m
    return out


def random_masks(rng, shape=(3, 160, 160), n=60, rmax=6):
    a = np.zeros(shape, bool)
    b = np.zeros(shape, bool)
    for m in (a, b):
        for _ in range(n):
            c = rng.integers(5, shape[1] - 5, size=2)
            z0 = int(rng.integers(0, 2))
            m |= blob(shape, c, int(rng.integers(2, rmax)), (z0, int(rng.integers(z0 + 1, 4))))
    return a, b


def test_agreement(seg):
    rng = np.random.default_rng(1)
    for trial in range(30):
        cars, af = random_masks(rng)
        for mo in (5, 20, 35):
            pl, ll, _ = seg.colocalize_objects_3d(cars, af, min_overlap=mo)
            cl = label(cars, connectivity=2)
            al = label(af, connectivity=2)
            sizes = np.bincount(al.ravel(), minlength=int(al.max()) + 1).astype(float)
            lip = mn.classify_cars(mn.object_coords(cl), al, sizes, mo)
            ours = np.isin(cl, np.flatnonzero(lip) + 1) & (cl > 0)
            assert np.array_equal(ours, ll > 0), (trial, mo)
            assert np.array_equal(cars & ~ours, pl > 0), (trial, mo)
    print("1. classify_cars matches colocalize_objects_3d on 90 random cases: passed")


def make_field(rng, colocated):
    shape = (3, 256, 256)
    cells = np.zeros(shape, bool)
    centers = [(64, 64), (64, 192), (192, 64), (192, 192)]
    for c in centers:
        cells |= blob(shape, c, 50)
    af = np.zeros(shape, bool)
    cars = np.zeros(shape, bool)
    for c in centers:
        for _ in range(6):
            ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(0, 35)
            p = (int(c[0] + rad * np.sin(ang)), int(c[1] + rad * np.cos(ang)))
            af |= blob(shape, p, 5)
            if colocated:
                cars |= blob(shape, p, 5)  # same granule seen in both channels
        if not colocated:
            # Uniform over the positions the null can use: fully inside the
            # cell (centre within 45 px of a 50 px cell, radius 5) and not
            # touching another CARS object.
            placed = 0
            while placed < 6:
                y, x = rng.uniform(-45, 45, size=2)
                if y * y + x * x > 45 * 45:
                    continue
                b = blob(shape, (int(c[0] + y), int(c[1] + x)), 5)
                grown = blob(shape, (int(c[0] + y), int(c[1] + x)), 7)
                if np.any(grown & cars):
                    continue
                cars |= b
                placed += 1
    return cars, af, cells


def test_colocated():
    rng = np.random.default_rng(2)
    cars, af, cells = make_field(rng, colocated=True)
    r = mn.null_test_field(cars, af, cells, min_overlap=35, n_iter=200, seed=3)
    s = mn.summarize(r.n_objects, r.n_lipidated, r.null_lipidated)
    print("2. colocated field:", {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}, "unplaced", r.n_unplaced)
    assert s["observed_fraction"] > 0.9 and s["null_fraction"] < 0.3 and s["p_value"] < 0.01
    r2 = mn.null_test_field(cars, af, cells, min_overlap=35, n_iter=100, seed=3, max_shift_px=15)
    s2 = mn.summarize(r2.n_objects, r2.n_lipidated, r2.null_lipidated)
    print("   local null (15 px):", round(s2["null_fraction"], 3), "p", round(s2["p_value"], 3))
    assert s2["null_fraction"] >= s["null_fraction"] - 0.05 and s2["p_value"] < 0.05
    print("   passed")


def test_random():
    pvals = []
    for k in range(20):
        rng = np.random.default_rng(100 + k)
        cars, af, cells = make_field(rng, colocated=False)
        r = mn.null_test_field(cars, af, cells, min_overlap=35, n_iter=200, seed=k)
        s = mn.summarize(r.n_objects, r.n_lipidated, r.null_lipidated)
        pvals.append(s["p_value"])
    # Under the null, p values should spread over (0, 1]; check that few are small.
    small = sum(p < 0.05 for p in pvals)
    print("3. random fields: p values", [round(p, 2) for p in pvals])
    assert small <= 3, small
    print("   passed")


if __name__ == "__main__":
    seg = load_original(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "lipid_code_snapshot"))
    test_agreement(seg)
    test_colocated()
    test_random()
    print("all checks passed")
