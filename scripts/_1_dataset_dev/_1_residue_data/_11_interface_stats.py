import pandas as pd
from pathlib import Path

def run_interface_stats(in_csv, out_csv):
    """
    Compute counts of different (binder, is_interface) combinations
    only for residues already present in out_csv.
    """

    df = pd.read_csv(in_csv)
    data_df = pd.read_csv(out_csv)


    # Keep only surface residues: in out_csv

    residue_keys = ["target_id", "resi", "resn"]

    df = df.merge(
        data_df[residue_keys].drop_duplicates(),
        on=residue_keys,
        how="inner"
    )


    # Create categories

    true_binder = df["binder"].astype(str) == "True"
    is_interface = df["is_interface"] == 1

    df["true_binder_interface"] = true_binder & is_interface
    df["both_false"] = (~true_binder) & (~is_interface)
    df["false_bind"] = (~true_binder) & is_interface
    df["no_interface"] = true_binder & (~is_interface)

   
    # Aggregate

    stats_df = (
        df
        .groupby(residue_keys)
        .agg(
            count_true_binder_interface=("true_binder_interface", "sum"),
            count_both_false=("both_false", "sum"),
            count_false_bind=("false_bind", "sum"),
            count_no_interface=("no_interface", "sum")
        )
        .reset_index()
    )

    # --------------------------------------------------
    # Add counts to existing out_csv rows
    # --------------------------------------------------
    merged_df = pd.merge(
        data_df,
        stats_df,
        on=residue_keys,
        how="left"
    )

    # Optional: residues with no matches get 0 instead of NaN
    count_cols = [
        "count_true_binder_interface",
        "count_both_false",
        "count_false_bind",
        "count_no_interface"
    ]

    merged_df[count_cols] = (
        merged_df[count_cols]
        .fillna(0)
        .astype(int)
    )

    merged_df.to_csv(out_csv, index=False)

    print(f"✅ Stats saved to {out_csv}")

    return merged_df
