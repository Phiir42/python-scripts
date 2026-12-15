#!/usr/bin/env python3
"""
prep_prism.py — run inside Spyder (or any IDE)

Creates / replaces the following worksheets:

    1. Prism Prep                     (raw, zeros kept)
    2. Prism Averages                 (donor-averaged, zeros kept)
    3. Prism Prep (no zeros)          (raw, zeros removed)
    4. Prism Averages (no zeros)      (donor-averaged, zeros removed)
    5. XY {Condition} {CellType}      (myelination vs metrics)
"""

import pathlib
import pandas as pd
from openpyxl import load_workbook
from typing import Optional
from pathlib import Path

# ── USER SETTINGS ─────────────────────────────────────────────────────────────
INPUT_FILE = r"D:\OneDrive - Stanford\Research Documents\AD Project\2025\AD Lipid Statistics.xlsx"  # ← edit to your aggregated file
OUTPUT_FILE = None  # leave None to get “…_prism.xlsx” in same folder
# ──────────────────────────────────────────────────────────────────────────────

# ── CONSTANTS ────────────────────────────────────────────────────────────────
CELL_TYPES = ["Microglia", "Astrocytes", "Neurons"]
METRICS = [
    ("pure_lipid_percentage", "Lipid Areas"),
    ("lipofuscin_percentage", "Lipofuscin Areas"),
    ("lipid_lipofuscin_percentage", "Lipidated Lipofuscin Areas"),
    ("myelination_percentage", "Myelination Percentage"),
]
FEATURES = [
    ("pure_lipid_count", "Lipid"),
    ("lipofuscin_count", "Lipofuscin"),
    ("lipid_lipofuscin_count", "Lipidated Lipofuscin"),
]
CONDITIONS = ["Control", "AD33", "AD44"]
# ──────────────────────────────────────────────────────────────────────────────


def _cond_donor_stub(file_name: str) -> str:
    parts = file_name.split("-", 2)
    return "-".join(parts[:2]) if len(parts) >= 2 else file_name


def build_prism_dataframe(xlsx: pathlib.Path, *, remove_zeros: bool = False) -> pd.DataFrame:
    cols, max_len = [], 0
    for metric_key, _ in METRICS:
        for cell in CELL_TYPES:
            for cond in CONDITIONS:
                sheet = f"{cond} {cell}"
                try:
                    df_sheet = pd.read_excel(xlsx, sheet_name=sheet)
                except Exception as e:
                    print(
                        f"[WARN] Missing sheet '{sheet}' ({e}); filling empty column for metric '{metric_key}'."
                    )
                    cols.append(pd.Series(dtype="float64", name=metric_key))
                    continue

                if metric_key in df_sheet.columns:
                    s = df_sheet[metric_key]
                else:
                    print(f"[WARN] Sheet '{sheet}' lacks column '{metric_key}'; filling NA.")
                    s = pd.Series([pd.NA] * len(df_sheet), name=metric_key)

                if remove_zeros:
                    s = s[s != 0].reset_index(drop=True)

                cols.append(s)
                max_len = max(max_len, len(s))

    padded = [s.reindex(range(max_len)).reset_index(drop=True) for s in cols]
    return pd.concat(padded, axis=1)


def build_prism_average_dataframe(
    xlsx: pathlib.Path, *, remove_zeros: bool = False
) -> pd.DataFrame:
    series_list = []
    donors: set[str] = set()

    for metric_key, _ in METRICS:
        for cell in CELL_TYPES:
            for cond in CONDITIONS:
                sheet = f"{cond} {cell}"
                try:
                    df_full = pd.read_excel(xlsx, sheet_name=sheet)
                except Exception as e:
                    print(
                        f"[WARN] Missing sheet '{sheet}' ({e}); filling NA column for averages of '{metric_key}'."
                    )
                    series_list.append(pd.Series(dtype="float64"))  # keep column position
                    continue

                # drop rows without a file name to avoid a NaN donor bucket
                df_full = df_full.dropna(subset=["file_name"]).copy()

                if metric_key in df_full.columns:
                    df = df_full[["file_name", metric_key]].copy()
                else:
                    print(
                        f"[WARN] Sheet '{sheet}' lacks column '{metric_key}'; filling NA for averages."
                    )
                    df = df_full[["file_name"]].copy()
                    df[metric_key] = pd.NA

                if remove_zeros:
                    df.loc[df[metric_key] == 0, metric_key] = pd.NA

                df["cond_donor"] = df["file_name"].map(_cond_donor_stub)
                s = df.groupby("cond_donor", dropna=False)[metric_key].mean()
                series_list.append(s)
                donors.update([idx for idx in s.index if pd.notna(idx)])

    donor_list = sorted(donors)
    padded = [s.reindex(donor_list) for s in series_list] if donor_list else []
    wide = pd.concat(padded, axis=1) if padded else pd.DataFrame(index=[])
    wide.insert(0, "cond_donor", donor_list)
    return wide


def _write_headers(ws, start_col: int):
    col = start_col
    for _metric_key, metric_title in METRICS:
        for cell in CELL_TYPES:
            start, end = col, col + len(CONDITIONS) - 1
            ws.merge_cells(start_row=1, start_column=start, end_row=1, end_column=end)
            ws.cell(row=1, column=start).value = f"{cell} {metric_title}"
            col = end + 1
    col = start_col
    for _ in range(len(METRICS) * len(CELL_TYPES)):
        for cond in CONDITIONS:
            ws.cell(row=2, column=col, value=cond)
            col += 1


def _write_df(ws, df: pd.DataFrame, *, id_col: bool = False):
    offset = 1 if id_col else 0
    if id_col:
        ws.merge_cells(start_row=1, start_column=1, end_row=2, end_column=1)
        ws.cell(row=1, column=1, value="Donor (cond-stub)")
    for r, row in enumerate(df.itertuples(index=False), start=3):
        for c, val in enumerate(row, start=1 + offset):
            ws.cell(row=r, column=c, value=val)


def add_prism_sheets(infile: pathlib.Path, outfile: pathlib.Path) -> None:
    wb = load_workbook(infile)
    df_raw = build_prism_dataframe(infile, remove_zeros=False)
    df_raw_nz = build_prism_dataframe(infile, remove_zeros=True)
    df_avg = build_prism_average_dataframe(infile, remove_zeros=False)
    df_avg_nz = build_prism_average_dataframe(infile, remove_zeros=True)

    sheet_specs = [
        ("Prism Prep", df_raw, False),
        ("Prism Averages", df_avg, True),
        ("Prism Prep (no zeros)", df_raw_nz, False),
        ("Prism Averages (no zeros)", df_avg_nz, True),
    ]
    for name, df, has_id in sheet_specs:
        if name in wb.sheetnames:
            del wb[name]
        ws = wb.create_sheet(name)
        _write_headers(ws, start_col=2 if has_id else 1)
        _write_df(ws, df, id_col=has_id)

    # ── NEW: add XY scatter data sheets ─────────────────────────────────────
    metrics_to_plot = [
        "pure_lipid_percentage",
        "lipofuscin_percentage",
        "lipid_lipofuscin_percentage",
    ]
    for cond in CONDITIONS:
        for cell in CELL_TYPES:
            sheet_in = f"{cond} {cell}"
            if sheet_in not in wb.sheetnames:
                continue
            # load the detailed sheet to get raw columns
            try:
                df_sheet = pd.read_excel(infile, sheet_name=sheet_in)
            except Exception as e:
                print(f"[WARN] Could not load sheet '{sheet_in}' for XY ({e}).")
                continue

            cols = ["myelination_percentage"] + metrics_to_plot
            existing = [c for c in cols if c in df_sheet.columns]
            if "myelination_percentage" not in existing:
                print(f"[INFO] Sheet '{sheet_in}' has no 'myelination_percentage'; skipping XY.")
                continue

            before = len(df_sheet)
            xy_df = df_sheet[existing].dropna(subset=["myelination_percentage"])
            dropped = before - len(xy_df)
            if dropped:
                print(
                    f"[INFO] XY '{sheet_in}': dropped {dropped} rows without myelination_percentage"
                )

            xy_df = xy_df.sort_values(by="myelination_percentage")

            xy_name = f"XY {cond} {cell}"
            if xy_name in wb.sheetnames:
                del wb[xy_name]
            ws_xy = wb.create_sheet(xy_name)
            # write header row
            for idx, col_name in enumerate(existing, start=1):
                ws_xy.cell(row=1, column=idx, value=col_name)
            # write data rows
            for r_idx, row in enumerate(xy_df.itertuples(index=False), start=2):
                for c_idx, val in enumerate(row, start=1):
                    ws_xy.cell(row=r_idx, column=c_idx, value=val)

    # ── NEW: Feature presence fractions (has vs none) ────────────────────────
    df_frac_long = build_feature_fraction_long(infile)

    # Long (per-donor) sheet
    name_long = "Fractions (long, per donor)"
    if name_long in wb.sheetnames:
        del wb[name_long]
    ws_long = wb.create_sheet(name_long)
    _write_df_simple(ws_long, df_frac_long)

    # Long (averages across donors) sheet
    name_long_avg = "Fractions (long, averages)"
    df_frac_avg = df_frac_long.groupby(["condition", "cell_type", "feature"], as_index=False)[
        ["has_pct", "none_pct"]
    ].mean()
    if name_long_avg in wb.sheetnames:
        del wb[name_long_avg]
    ws_long_avg = wb.create_sheet(name_long_avg)
    _write_df_simple(ws_long_avg, df_frac_avg)

    # Wide per-donor sheets for Prism (Has / None)
    df_has_wide = build_fraction_wide_dataframe(infile, state="has")
    df_none_wide = build_fraction_wide_dataframe(infile, state="none")

    specs = [
        ("Fractions (Has) — per donor", df_has_wide, "Has"),
        ("Fractions (None) — per donor", df_none_wide, "None"),
    ]
    for sheet_name, df_wide, state_title in specs:
        if sheet_name in wb.sheetnames:
            del wb[sheet_name]
        ws = wb.create_sheet(sheet_name)
        _write_fraction_headers(ws, state_title=state_title, start_col=2)
        _write_df(ws, df_wide, id_col=True)

    wb.save(outfile)


def build_feature_fraction_long(xlsx: pathlib.Path) -> pd.DataFrame:
    """
    Build a tidy (long) table with fractions per donor:
      columns: cond_donor, condition, cell_type, feature, has_pct, none_pct
      has_pct = 100 * mean(count > 0) computed over rows where the count column is present (non-NA).
    """
    rows = []
    for cell in CELL_TYPES:
        for cond in CONDITIONS:
            sheet = f"{cond} {cell}"
            try:
                df = pd.read_excel(xlsx, sheet_name=sheet)
            except Exception as e:
                print(f"[WARN] Missing/unreadable sheet '{sheet}': {e}")
                continue
            if df is None or len(df) == 0:
                continue

            # Ensure required columns exist
            df = df.copy()
            if "file_name" not in df.columns:
                df["file_name"] = "unknown"
            for count_col, _ in FEATURES:
                if count_col not in df.columns:
                    # Treat as missing, not zero ⇒ avoid biasing "none"
                    df[count_col] = pd.NA

            df["cond_donor"] = df["file_name"].map(_cond_donor_stub)

            for donor, g in df.groupby("cond_donor", dropna=False):
                for count_col, feat_label in FEATURES:
                    col = g[count_col]
                    mask = col.notna()
                    if mask.any():
                        has_pct = 100.0 * (col[mask] > 0).mean()
                        none_pct = 100.0 - has_pct
                    else:
                        has_pct = pd.NA
                        none_pct = pd.NA
                    rows.append(
                        {
                            "cond_donor": donor,
                            "condition": cond,
                            "cell_type": cell,
                            "feature": feat_label,
                            "has_pct": has_pct,
                            "none_pct": none_pct,
                        }
                    )
    return pd.DataFrame(rows)


def build_fraction_wide_dataframe(xlsx: pathlib.Path, *, state: str = "has") -> pd.DataFrame:
    """
    Wide format per-donor table arranged for Prism:
      columns in blocks of len(CONDITIONS) per (CellType × Feature),
      values are has_pct or none_pct.
    """
    assert state in {"has", "none"}
    value_col = "has_pct" if state == "has" else "none_pct"
    long_df = build_feature_fraction_long(xlsx)

    donors = sorted(long_df["cond_donor"].dropna().unique().tolist())
    series_list = []

    # Column order: by CELL_TYPES, then FEATURES, then CONDITIONS
    for cell in CELL_TYPES:
        for _count_col, feat_label in FEATURES:
            for cond in CONDITIONS:
                mask = (
                    (long_df["cell_type"] == cell)
                    & (long_df["feature"] == feat_label)
                    & (long_df["condition"] == cond)
                )
                s = long_df.loc[mask, ["cond_donor", value_col]].set_index("cond_donor")[value_col]
                s = s.reindex(donors)
                series_list.append(s)

    wide = pd.concat(series_list, axis=1)
    wide.insert(0, "cond_donor", donors)
    return wide


def _write_fraction_headers(ws, state_title: str, start_col: int = 2):
    """
    Row 1 merges by (CellType × Feature), row 2 lists CONDITIONS under each group.
    """
    col = start_col
    for cell in CELL_TYPES:
        for _count_col, feat_label in FEATURES:
            start, end = col, col + len(CONDITIONS) - 1
            ws.merge_cells(start_row=1, start_column=start, end_row=1, end_column=end)
            ws.cell(row=1, column=start).value = f"{cell} — {feat_label} ({state_title})"
            for cond in CONDITIONS:
                ws.cell(row=2, column=col, value=cond)
                col += 1


def _write_df_simple(ws, df: pd.DataFrame):
    """Write a DataFrame with a single header row (no merges)."""
    for j, col in enumerate(df.columns, start=1):
        ws.cell(row=1, column=j, value=str(col))
    for r, row in enumerate(df.itertuples(index=False), start=2):
        for c, val in enumerate(row, start=1):
            ws.cell(row=r, column=c, value=val)


def _as_path(p: Optional[str]) -> Path:
    if p is None:
        raise ValueError("Expected a file path, got None (did you cancel the file chooser?)")
    return Path(p)


def main() -> None:
    in_path = _as_path(INPUT_FILE).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Input file not found: {in_path}")
    out_path = (
        _as_path(OUTPUT_FILE).expanduser().resolve()
        if OUTPUT_FILE
        else in_path.with_name(in_path.stem + "_prism.xlsx")
    )
    add_prism_sheets(in_path, out_path)
    print(f"✅  All Prism sheets (including XY scatter) added.  Saved to: {out_path}")


if __name__ == "__main__":
    main()
