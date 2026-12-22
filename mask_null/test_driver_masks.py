"""Smoke test: run_mask_null.field_masks with the real lipid_analysis functions and a
real AD config, on a synthetic stand-in for the ND2 reader (no microscope files).
Checks that the calls and arguments match the code; it says nothing about real data.
Run: python test_driver_masks.py <folder containing lipid_analysis> <config.py>
"""
import importlib
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


class FakeND2:
    def __init__(self, stacks):
        self.stacks = stacks  # dict channel -> (Z,H,W)
        self.sizes = {"z": 3, "v": 1}

    def get_frame_2D(self, v=0, c=0, z=0):
        return self.stacks[c][z]


def main(code, cfg):
    pkg = types.ModuleType("lipid_analysis")
    pkg.__path__ = [os.path.join(code, "lipid_analysis")]
    sys.modules["lipid_analysis"] = pkg
    la = types.SimpleNamespace(
        constants=importlib.import_module("lipid_analysis.constants"),
        imaging=importlib.import_module("lipid_analysis.imaging"),
        segmentation=importlib.import_module("lipid_analysis.segmentation"),
        config_utils=importlib.import_module("lipid_analysis.config_utils"),
    )
    la.constants.VERBOSE = False
    import run_mask_null as rmn
    import mask_null as mn

    config = la.config_utils.load_config(cfg)
    rng = np.random.default_rng(0)
    H = W = 512
    yy, xx = np.mgrid[:H, :W]
    cell = ((yy - 256) ** 2 + (xx - 256) ** 2 < 90 ** 2).astype(float)
    granules = np.zeros((H, W))
    for _ in range(25):
        cy, cx = rng.integers(190, 320, size=2)
        granules += 3000 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 4.0 ** 2))
    def stack(img):
        return np.stack([img + rng.normal(100, 10, (H, W)) for _ in range(3)])
    ch = config["channel_map"]
    fl = FakeND2({ch["DAPI"]: stack(np.zeros((H, W))), ch["IBA1"]: stack(2000 * cell),
                  ch["Autofluorescence"]: stack(granules), ch["GFAP"]: stack(np.zeros((H, W)))})
    cars = FakeND2({la.constants.CARS_CH: stack(granules)})
    ref = np.ones((H, W), dtype=np.float32)
    cars_m, af_m, cells, mo = rmn.field_masks(fl, cars, 0, ref, config, ["IBA1"], la)
    print("CARS voxels", int(cars_m.sum()), "AF voxels", int(af_m.sum()),
          "IBA1 voxels", int(cells["IBA1"].sum()), "min_overlap", mo)
    r = mn.null_test_field(cars_m, af_m, cells["IBA1"], mo, n_iter=20, seed=1)
    print(mn.summarize(r.n_objects, r.n_lipidated, r.null_lipidated), "unplaced", r.n_unplaced)
    assert cars_m.shape == (3, H, W) and cells["IBA1"].any() and mo == 35
    print("driver mask path ran")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
