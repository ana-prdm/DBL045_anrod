import pandas as pd
import numpy as np


def run_patch_features(
    res_data_csv,
    patch_csv,
    patch_feature_csv
):
    """
    Create one biologically interpretable feature row per patch.

    Parameters
    ----------
    res_data_csv : str
        Residue-level feature CSV.

    patch_csv : str
        Patch definition CSV. Must contain:
        target_id, patch_num, patch_score, patch_residues

    patch_feature_csv : str
        Output patch-level feature CSV.
    """

    # =====================================================
    # Load data
    # =====================================================

    residues = pd.read_csv(res_data_csv)
    patches = pd.read_csv(patch_csv)

    # =====================================================
    # Amino-acid classes
    # =====================================================

    hydrophobic = {
        "ALA", "VAL", "ILE", "LEU",
        "MET", "PHE", "TRP", "TYR"
    }

    polar = {
        "SER", "THR", "ASN", "GLN", "CYS"
    }

    positive = {
        "LYS", "ARG", "HIS"
    }

    negative = {
        "ASP", "GLU"
    }

    patch_rows = []

    # =====================================================
    # Process patches
    # =====================================================

    for _, patch in patches.iterrows():

        target_id = patch["target_id"]

        patch_residues = [
            int(x)
            for x in str(
                patch["patch_residues"]
            ).split()
        ]

        patch_df = residues[
            (residues["target_id"] == target_id)
            &
            (residues["resi"].isin(patch_residues))
        ].copy()

        if patch_df.empty:
            print(
                f"Warning: no residues found for "
                f"{target_id}, patch {patch['patch_num']}"
            )
            continue

        patch_size = len(patch_df)

        row = {
            "target_id": target_id,
            "patch_num": patch["patch_num"],
            "patch_score": patch["patch_score"],
            "patch_size": patch_size,
        }

        # =================================================
        # Exposure
        # =================================================

        row["rel_sasa_mean"] = (
            patch_df["rel_sasa"].mean()
        )

        row["exposed_fraction"] = (
            patch_df["rel_sasa"] > 0.25
        ).mean()

        # Total accessible surface area of the patch
        row["total_sasa_sum"] = (
            patch_df["total_sasa"].sum()
        )

        # =================================================
        # Hydrophobicity and polarity
        # =================================================

        row["hydrophobicity_mean"] = (
            patch_df["hydrophobicity"].mean()
        )

        row["hydrophobicity_std"] = (
            patch_df["hydrophobicity"].std(ddof=0)
        )

        row["hopp_woods_mean"] = (
            patch_df["hopp_woods"].mean()
        )

        # =================================================
        # Flexibility
        # =================================================

        row["flexibility_mean"] = (
            patch_df["flexibility"].mean()
        )

        row["flexibility_std"] = (
            patch_df["flexibility"].std(ddof=0)
        )

        # =================================================
        # Local packing / surface geometry proxy
        # =================================================

        row["n_neighbors_mean"] = (
            patch_df["n_neighbors"].mean()
        )

        row["n_neighbors_std"] = (
            patch_df["n_neighbors"].std(ddof=0)
        )

        # =================================================
        # Hydrogen bonding
        # =================================================

        row["hbonds_mean"] = (
            patch_df["hbonds"].mean()
        )

        # =================================================
        # Charge
        # =================================================

        row["net_charge"] = (
            patch_df["charge"].sum()
        )

        row["abs_charge_sum"] = (
            patch_df["charge"].abs().sum()
        )

        # Normalize charge by patch size so differently
        # sized patches can be compared more directly.
        row["net_charge_per_residue"] = (
            row["net_charge"] / patch_size
        )

        row["abs_charge_per_residue"] = (
            row["abs_charge_sum"] / patch_size
        )

        # =================================================
        # Amino-acid class composition
        # =================================================

        residue_names = patch_df["resn"]

        row["frac_hydrophobic"] = (
            residue_names.isin(hydrophobic).mean()
        )

        row["frac_polar"] = (
            residue_names.isin(polar).mean()
        )

        row["frac_positive"] = (
            residue_names.isin(positive).mean()
        )

        row["frac_negative"] = (
            residue_names.isin(negative).mean()
        )

        # Glycine and proline are retained separately
        # because of their distinct structural roles.
        row["frac_glycine"] = (
            residue_names.eq("GLY").mean()
        )

        row["frac_proline"] = (
            residue_names.eq("PRO").mean()
        )

        # =================================================
        # Secondary structure
        # =================================================

        ss_counts = (
            patch_df["ss_simple"]
            .value_counts(normalize=True)
        )

        row["frac_helix"] = (
            ss_counts.get("H", 0.0)
        )

        row["frac_sheet"] = (
            ss_counts.get("E", 0.0)
        )

        row["frac_coil"] = (
            ss_counts.get("C", 0.0)
        )

        patch_rows.append(row)

    # =====================================================
    # Save
    # =====================================================

    result = pd.DataFrame(patch_rows)

    if result.empty:
        raise ValueError(
            "No patch feature rows were created. "
            "Check target IDs and residue numbering."
        )

    # Identify unexpected missing or infinite values.
    numeric_cols = result.select_dtypes(
        include=[np.number]
    ).columns

    result[numeric_cols] = result[
        numeric_cols
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    n_before = len(result)

    rows_with_nan = result[
        numeric_cols
    ].isna().any(axis=1)

    n_removed = int(rows_with_nan.sum())

    if n_removed > 0:
        print(
            f"Removing {n_removed} patches with "
            f"undefined numeric features "
            f"({100 * n_removed / n_before:.3f}%)."
        )

        result = (
            result.loc[~rows_with_nan]
            .reset_index(drop=True)
        )

    result.to_csv(
        patch_feature_csv,
        index=False
    )

    print(
        f"Saved {len(result)} patch feature rows to "
        f"{patch_feature_csv}"
    )

    print(
        f"Generated {len(result.columns) - 3} "
        "patch descriptors."
    )