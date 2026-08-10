import pandas as pd
from pathlib import Path

def run_binding(out_csv, data_csv):
    
    # --- 1. Load files ---
    df_binding = pd.read_csv(data_csv)
    df_residues = pd.read_csv(out_csv)
    
    print("Binding columns:")
    print(df_binding.columns.tolist())

    print("Residue columns:")
    print(df_residues.columns.tolist())

    # --- 4. Merge ---
    # Each binder in residue file gets its matching target_id + binding
    # repeated across all residue rows
    df_merged = df_residues.merge(
        df_binding,
        left_on="binder_id",
        right_on="binder_id",
        how="left"
    )

    # Renumber resi per binder_id starting from 1
    df_merged["resi"] = df_merged.groupby("binder_id").cumcount() + 1

    # --- 6. Save ---
    df_merged.to_csv(out_csv, index=False)

    print(f"✅ Merged residue dataset saved to: {out_csv}")
    print(f"Rows: {len(df_merged)}")

    # Optional check for unmatched binders
    missing = df_merged["target_id"].isna().sum()
    if missing > 0:
        print(f"⚠️ Warning: {missing} residue rows had no binder match")

    return df_merged
