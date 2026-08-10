import pandas as pd

def update_dataset(dataset_df, feature_df, columns):
    """
    Update existing rows in dataset_df with values from feature_df.

    Matching keys:
        pdb, chain, resi, resn

    Parameters
    ----------
    dataset_df : pd.DataFrame
    feature_df : pd.DataFrame
    columns : list[str]
        Columns to copy from feature_df

    Returns
    -------
    pd.DataFrame
    """

    for _, row in feature_df.iterrows():

        mask = (
            (dataset_df["target_id"] == row["target_id"]) &
            (dataset_df["chain"] == row["chain"]) &
            (dataset_df["resi"] == row["resi"]) &
            (dataset_df["resn"] == row["resn"])
        )

        for col in columns:
            dataset_df.loc[mask, col] = row[col]

    return dataset_df

def save_updated_dataset(out_csv, feature_df, feature_cols):
    dataset_df = pd.read_csv(out_csv)

    dataset_df = update_dataset(
        dataset_df,
        feature_df,
        feature_cols
    )

    dataset_df.to_csv(out_csv, index=False)

    return dataset_df

