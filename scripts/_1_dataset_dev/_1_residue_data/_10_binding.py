import pandas as pd

def run_binding(out_csv, data_csv):

    # Load files
    df_binding = pd.read_csv(data_csv)
    df_residues = pd.read_csv(out_csv)

    # Keep only the columns needed for the merge
    df_binding = df_binding[["binder_id", "binder", "target_id"]]

    # Merge binding information onto residue dataset
    df_merged = df_residues.merge(
        df_binding,
        on="binder_id",
        how="left"
    )

    # Save updated dataset
    df_merged.to_csv(out_csv, index=False)

    print(f"✅ Binding information added to: {out_csv}")
    print(f"Rows: {len(df_merged)}")

    # Check for unmatched binders
    missing = df_merged["binder"].isna().sum()
    if missing > 0:
        print(f"⚠️ Warning: {missing} residue rows had no matching binder")

    return df_merged