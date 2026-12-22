import re
import pandas as pd
import numpy as np

xlsx = r"D:/OneDrive - Stanford/Research Documents/Python Scripts/auxillary_scripts/AD Lipid Statistics.xlsx"
out_prefix = "fig2D_outliers"

METRICS = {
    "lipidated_lipofuscin": "lipid_lipofuscin_percentage",
    "pure_lipid": "pure_lipid_percentage",
    "lipofuscin": "lipofuscin_percentage",
}
CATS = ["Control", "AD33", "AD44"]
CELLTYPES = ["Microglia", "Astrocytes", "Neurons"]

# Extract donor token between category- and next hyphen:
# e.g., AD44-S1159-DAPI-... -> S1159
DONOR_RE = re.compile(r"^(Control|AD33|AD44)-([^-]+)-")

def control_threshold(df_control, metric, pct=97.5):
    vals = pd.to_numeric(df_control[metric], errors="coerce").dropna().to_numpy()
    return float(np.percentile(vals, pct))

def add_donor_id(df):
    donors = df["file_name"].astype(str).str.extract(DONOR_RE)[1]
    if donors.isna().any():
        bad = df.loc[donors.isna(), "file_name"].head(5).tolist()
        raise ValueError(f"Could not parse donor_id from some file_name values. Examples: {bad}")
    df2 = df.copy()
    df2["donor_id"] = donors
    return df2

def outlier_rate_by_donor(df, metric, thr):
    vals = pd.to_numeric(df[metric], errors="coerce")
    df2 = df.copy()
    df2["_is_outlier"] = vals > thr
    grp = df2.groupby("donor_id")["_is_outlier"].agg(["sum","count"]).reset_index()
    grp["percent_outlier"] = 100.0 * grp["sum"] / grp["count"]
    return grp.rename(columns={"sum":"n_outliers", "count":"n_cells"})

for label, metric in METRICS.items():
    for ct in CELLTYPES:
        # Threshold from Control (per cell type)
        dfC = pd.read_excel(xlsx, sheet_name=f"Control {ct}")
        dfC = add_donor_id(dfC)
        thr = control_threshold(dfC, metric, pct=97.5)

        # donor-level percent outlier lists by category
        donor_lists = {}
        donor_names = {}
        maxlen = 0

        for cat in CATS:
            df = pd.read_excel(xlsx, sheet_name=f"{cat} {ct}")
            df = add_donor_id(df)
            per_donor = outlier_rate_by_donor(df, metric, thr).sort_values("donor_id")
            donor_lists[cat] = per_donor["percent_outlier"].tolist()
            donor_names[cat] = per_donor["donor_id"].tolist()
            maxlen = max(maxlen, len(donor_lists[cat]))

        # Prism-friendly columns: unequal lengths padded with NaN
        out = pd.DataFrame({
            "Control": donor_lists["Control"] + [np.nan]*(maxlen-len(donor_lists["Control"])),
            "AD33": donor_lists["AD33"] + [np.nan]*(maxlen-len(donor_lists["AD33"])),
            "AD44": donor_lists["AD44"] + [np.nan]*(maxlen-len(donor_lists["AD44"])),
        })
        out_csv = f"{out_prefix}_BYDONOR_PRISM_{label}_{ct}.csv"
        out.to_csv(out_csv, index=False)

        # Optional: donor IDs for traceability
        out_names = pd.DataFrame({
            "Control_donor": donor_names["Control"] + [""]*(maxlen-len(donor_names["Control"])),
            "AD33_donor": donor_names["AD33"] + [""]*(maxlen-len(donor_names["AD33"])),
            "AD44_donor": donor_names["AD44"] + [""]*(maxlen-len(donor_names["AD44"])),
        })
        out_names.to_csv(f"{out_prefix}_BYDONOR_PRISM_{label}_{ct}_donors.csv", index=False)

print("Wrote donor-level Prism CSVs.")
