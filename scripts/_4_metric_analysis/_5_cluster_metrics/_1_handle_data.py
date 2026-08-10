import pandas as pd


def target_cluster_matrix(patch_csv, cluster_matrix, binder_csv,binder_clusters):
    """
    Create a binary target-by-cluster matrix.

    Parameters
    ----------
    input_csv : str
        Path to the input CSV containing one row per patch.
    output_csv : str, optional
        If provided, saves the resulting matrix to this file.

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns:
        target_id, cluster0, cluster1, cluster2, cluster3, cluster4
    """

    # Read input
    df = pd.read_csv(patch_csv)

    # Mark presence of a patch
    df["present"] = 1

    # Pivot to target x cluster
    result = (
        df.pivot_table(
            index="target_id",
            columns="predicted_cluster",
            values="present",
            aggfunc="max",
            fill_value=0,
        )
        .reindex(columns=range(5), fill_value=0)
        .astype(int)
    )

    # Rename columns
    result.columns = [f"cluster{i}" for i in result.columns]

    # Convert index back to a column
    result = result.reset_index()

    # Save if requested
    if cluster_matrix is not None:
        result.to_csv(cluster_matrix, index=False)

    # Input files
    clusters_file = cluster_matrix  
    binders_file = binder_csv    

    # Output file
    output_file = binder_clusters

    # Read CSVs
    clusters = pd.read_csv(clusters_file)
    binders = pd.read_csv(binders_file)

    # Merge by target_id
    merged = binders.merge(
        clusters,
        on="target_id",
        how="inner"
    )

    # Save result
    merged.to_csv(output_file, index=False)

    print(f"Merged CSV saved to {output_file}")