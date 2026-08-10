import numpy as np
import pandas as pd


# Parsing Function

def parse_neighbors(neighbor_str):
    """
    Convert neighbor string into a list of residue numbers.
    "2 231 3" to [2, 231, 3]
    """

    if pd.isna(neighbor_str) or not str(neighbor_str).strip():
        return []

    return [int(x) for x in str(neighbor_str).split()]


# Main Function

def run_nfeatures(
    out_csv,
    id_col="target_id",
    resid_col="resi",
    sasa_col="total_sasa",
    neighbors_col="neighbors"
):
    """
    Calculate neighborhood-level residue features.

    For each residue:

    - Identify neighboring residues
    - Calculate statistics over neighboring residues
    - Add biologically useful contextual metrics

    Statistics computed for every numeric feature:

        mean
        std
        min
        max
        IQR

    Additional metrics:

        nbr_count
        nbr_hydrophobic_ratio
        nbr_charged_ratio
        nbr_avg_neighbor_degree
        nbr_sasa_weighted_hydrophobicity

    Parameters
    ----------
    out_csv : str or Path
        Dataset CSV.

    id_col : str
        Target identifier column.

    resid_col : str
        Residue identifier column.

    neighbors_col : str
        Column containing neighbor residue numbers.

    Returns
    -------
    pd.DataFrame
        Updated dataframe.
    """

    # Load dataset
    df = pd.read_csv(out_csv)

    # Parse neighbors
    df["neighbor_list"] = df[neighbors_col].apply(parse_neighbors)

    # Data columns to analyse
    exclude_cols = {
        id_col,
        resid_col,
        sasa_col,
        neighbors_col,
        "neighbor_list"
    }

    numeric_cols = [
        col
        for col in df.select_dtypes(include=np.number).columns
        if col not in exclude_cols
    ]

    # Build lookup:(target_id, residue_number) to df index

    residue_lookup = {
        (target, resi): idx
        for idx, (target, resi)
        in enumerate(zip(df[id_col], df[resid_col]))
    }

    # Empty feature template with features to calculate

    stats_names = [
        "mean",
        "std",
        "iqr"
    ]

    empty_features = {
        f"nbr_{col}_{stat}": np.nan
        for col in numeric_cols
        for stat in stats_names
    }

    empty_features.update({
        "nbr_count": 0,
        "nbr_hydrophobic_ratio": np.nan,
        "nbr_charged_ratio": np.nan,
    })


    # Check for columns
    has_hydrophobicity = "hydrophobicity" in df.columns
    has_charge = "charge" in df.columns


    # Main loop

    results = []

    #loop over resides
    for row in df.itertuples():

        target = getattr(row, id_col)
        neighbors = row.neighbor_list

        # Find neighbors that exist in dataframe
        neighbor_indices = [
            residue_lookup[(target, nbr)]
            for nbr in neighbors
            if (target, nbr) in residue_lookup
        ]

        # No valid neighbors
        if not neighbor_indices:
            results.append(empty_features.copy())
            continue

        nbr_df = df.loc[neighbor_indices]

        feature_dict = {}

        # Statistical analysis 

        stats_df = nbr_df[numeric_cols].agg(
            ["mean", "std"]
        )

        q1 = nbr_df[numeric_cols].quantile(0.25)
        q3 = nbr_df[numeric_cols].quantile(0.75)
        iqr = q3 - q1

        for col in numeric_cols:

            feature_dict[f"nbr_{col}_mean"] = stats_df.loc["mean", col]
            feature_dict[f"nbr_{col}_std"] = stats_df.loc["std", col]
            feature_dict[f"nbr_{col}_iqr"] = iqr[col]


        # Additional metrics

        feature_dict["nbr_count"] = len(nbr_df)

        if has_hydrophobicity:
            feature_dict["nbr_hydrophobic_ratio"] = (
                nbr_df["hydrophobicity"] > 0
            ).mean()

        if has_charge:
            feature_dict["nbr_charged_ratio"] = (
                nbr_df["charge"] != 0
            ).mean()

        results.append(feature_dict)

    # Merge neighborhood features

    neighborhood_df = pd.DataFrame(
        results,
        index=df.index
    )

    df = df.drop(columns=["neighbor_list"])

    df_final = pd.concat(
        [df, neighborhood_df],
        axis=1
    )

    # Save
    df_final.to_csv(out_csv, index=False)

    print(f"✅ Neighborhood features added to {out_csv}")

    return df_final