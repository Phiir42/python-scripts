# Randomized-mask control (CARS/AD resubmission, Reviewer 1 major 2)

Asks how many CARS objects the paper's class rule would call lipidated lipofuscin
(CARS+/AF+) by chance. AF granules and cell masks stay where they are; each
intracellular CARS object is moved, shape and z-planes unchanged, to a random
place in the same cell where it touches no other CARS object, and the rule is
applied again. 200 repeats per field. Two versions:

- `cell` null: anywhere in the cell.
- `local` null: at most 2 um from where the object really is (set with
  `--local-shift-um`). This keeps objects in their own part of the soma, so it
  tests whether CARS and AF match more closely than their shared preference for
  the same region (for example around the nucleus).

Files:
- `mask_null.py`: the control. `classify_cars` reproduces
  `segmentation.colocalize_objects_3d` (commit 14669ba) for CARS objects.
- `run_mask_null.py`: runs it on the real 100x fields. Masks are built with the
  same lipid_analysis calls and config values as `analysis.process_nd2_pair`.
  Reads the ND2 files, writes only to `--out`.
- `test_mask_null.py`: synthetic checks. `python test_mask_null.py ../lipid_code_snapshot`
- `test_driver_masks.py`: runs the driver's mask code with the real
  lipid_analysis functions and config_AD3a on a synthetic stand-in for an ND2
  file. Checks the calls only.

Checked (Dec 18, Python 3.13, numpy 2.5, scipy 1.18, scikit-image 0.26):
- `classify_cars` gave the same lipidated objects as `colocalize_objects_3d` in
  90 of 90 random 3D cases (three `min_overlap` values).
- Field with CARS objects on top of AF granules: 16 of 16 lipidated, null mean
  2.7 (17%), p = 0.005; local null 38%, p = 0.01.
- 20 fields with CARS placed at random: p values spread from 0.05 to 0.99, so the
  test does not report a match when there is none.
- Driver mask code runs with the real functions and config.

Not checked: any real ND2 file, nd2reader, run time, or the control configs
(they are not in the repo snapshot; only the 12 AD configs are).

Running on the PC with the data. The verified copy is in
`Stanford Rescue` under your Windows user folder (`$env:USERPROFILE\Stanford Rescue`) (copied Dec 19, keeps the OneDrive layout:
`Research Documents\AD Project\2025\AD3a` ... `AD4f`, `Research Documents\Python Scripts`).
The configs say `D:\OneDrive - Stanford\...`; `--root` swaps that prefix for the
rescue folder (lipid_analysis path_utils), so `AD3a` resolves to
`$env:USERPROFILE\Stanford Rescue\Research Documents\AD Project\2025\AD3a`.
Save this folder as `$env:USERPROFILE\Stanford Rescue\mask_null` and use the
Python environment that runs lipid_analysis (it needs nd2reader).

Commands are for PowerShell, which fills in `$env:USERPROFILE` inside double quotes.

Pilot, one config, two file pairs, 20 repeats:

    cd "$env:USERPROFILE\Stanford Rescue\mask_null"
    python run_mask_null.py --code "$env:USERPROFILE\Stanford Rescue\Research Documents\Python Scripts" --configs "$env:USERPROFILE\Stanford Rescue\Research Documents\Python Scripts\config_files\config_AD3a.py" --root "$env:USERPROFILE\Stanford Rescue" --out mask_null_pilot --max-pairs 2 --n-iter 20

Full run, all twelve AD configs, 200 repeats:

    python run_mask_null.py --code "$env:USERPROFILE\Stanford Rescue\Research Documents\Python Scripts" --configs "$env:USERPROFILE\Stanford Rescue\Research Documents\Python Scripts\config_files\config_AD*.py" --root "$env:USERPROFILE\Stanford Rescue" --out mask_null_results

`summary.csv` gives, per config and marker and per marker over all configs: CARS
objects in cells, observed lipidated count, null mean and 95% range, the share of
the observed count that chance alone would produce (`chance_share_of_observed`)
and a one-sided permutation p value. `unplaced_per_iter` in `fields.csv` counts
objects that could not be moved (they stay in place, which raises the null).
