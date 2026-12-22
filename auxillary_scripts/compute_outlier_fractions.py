#!/usr/bin/env python3
import argparse
import re
import pandas as pd
import numpy as np

METRICS = {
    "pure_lipid_percentage": "Pure lipid (CARS+/AF−)",
    "lipid_lipofuscin_percentage": "Lipidated lipofuscin (CARS+/AF+)",
    "lipofuscin_percentage": "Lipofuscin (CARS−/AF+)",
}

SHEET_RE = re.compile(r"^(Control|AD33|AD44)\s+(Microglia|Astrocytes|Neurons)$")

def compute_thresholds(control_dfs: dict, percentile: float) -> pd.DataFrame:
    """
    control_dfs: dict like {"Microglia": df, "Astrocytes": df, "Neurons": df}
    Returns a table of thresholds: cell_type, metric, threshold
    """
    rows = []
    for cell_type, df in control_dfs.items():
        for metric in METRICS.keys():
            if metric not in df.columns:
                raise KeyError(f"Missing column '{metric}' in Control {cell_type} sheet.")
            vals = pd.to_numeric(df[metric], errors="coerce").dropna().to_numpy()
            if len(vals) == 0:
                raise ValueError(f"No numeric values found for {metric} in Control {cell_type}.")
            thr = float(np.percentile(vals, percentile))
            rows.append({"cell_type": cell_type, "metric": metric, "threshold": thr})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True, help="Path to AD Lipid Statistics.xlsx")
    ap.add_argument("--out_prefix", default="outliers", help="Prefix for output files")
    ap.add_argument("--percentile", type=float, default=97.5, help="Control percentile cutoff")
    args = ap.parse_args()

    # Load all sheets
    xl = pd.ExcelFile(args.xlsx)
    sheets = xl.sheet_names

    # Parse sheets into (category, cell_type) -> df
    data = {}
    for s in sheets:
        m = SHEET_RE.match(s.strip())
        if not m:
            continue
        category, cell_type = m.group(1), m.group(2)
        df = pd.read_excel(args.xlsx, sheet_name=s)
        data[(category, cell_type)] = df

    # Confirm we have the expected 9 sheets
    expected = [(c, t) for c in ["Control", "AD33", "AD44"] for t in ["Microglia", "Astrocytes", "Neurons"]]
    missing = [k for k in expected if k not in data]
    if missing:
        raise ValueError(f"Missing expected sheets: {missing}")

    # Thresholds from Control
    control_dfs = {ct: data[("Control", ct)] for ct in ["Microglia", "Astrocytes", "Neurons"]}
    thr_df = compute_thresholds(control_dfs, args.percentile)
    thr_path = f"{args.out_prefix}_thresholds.csv"
    thr_df.to_csv(thr_path, index=False)

    # Compute outlier fractions for all categories/cell types/metrics
    out_rows = []
    for (category, cell_type), df in data.items():
        for metric, metric_label in METRICS.items():
            thr = float(thr_df.loc[(thr_df["cell_type"] == cell_type) & (thr_df["metric"] == metric), "threshold"].iloc[0])
            vals = pd.to_numeric(df[metric], errors="coerce")

            n_total = int(len(vals))
            # Treat NaN as not-outlier but still counted in denominator (conservative)
            n_outlier = int((vals > thr).sum(skipna=True))

            out_rows.append({
                "category": category,
                "cell_type": cell_type,
                "metric": metric,
                "metric_label": metric_label,
                "threshold_control_p97_5": thr,
                "n_total_cells": n_total,
                "n_outlier_cells": n_outlier,
                "fraction_outlier": (n_outlier / n_total) if n_total else np.nan,
                "percent_outlier": (100.0 * n_outlier / n_total) if n_total else np.nan,
            })

    out_df = pd.DataFrame(out_rows)
    out_long_path = f"{args.out_prefix}_fractions_long.csv"
    out_df.to_csv(out_long_path, index=False)

    # Make Prism-ready wide tables (rows=category, cols=cell_type) for each metric
    def prism_wide(metric: str) -> pd.DataFrame:
        sub = out_df[out_df["metric"] == metric].copy()
        wide = sub.pivot(index="category", columns="cell_type", values="percent_outlier")
        # Enforce row order
        wide = wide.reindex(["Control", "AD33", "AD44"])
        # Enforce column order
        wide = wide[["Microglia", "Astrocytes", "Neurons"]]
        wide.index.name = "Category"
        return wide.reset_index()

    prism_files = {
        "lipidated_lipofuscin": "lipid_lipofuscin_percentage",
        "pure_lipid": "pure_lipid_percentage",
        "lipofuscin": "lipofuscin_percentage",
    }

    for name, metric in prism_files.items():
        wide = prism_wide(metric)
        wide_path = f"{args.out_prefix}_prism_{name}.csv"
        wide.to_csv(wide_path, index=False)

    print("Wrote:")
    print(" -", thr_path)
    print(" -", out_long_path)
    for name in prism_files.keys():
        print(" -", f"{args.out_prefix}_prism_{name}.csv")

if __name__ == "__main__":
    main()
