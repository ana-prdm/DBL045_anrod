import pandas as pd
import joblib
import numpy as np


def run_model(
    input_csv,
    output_csv,
    model_file,
    model_scaler,
    model_features,
    id_columns=("target_id", "chain", "resi")
):
    """
    Predict residue interface scores using a trained LogisticRegression model.

    The residue_score is the predicted probability that a residue belongs
    to the interface class.
    """

    # Load trained objects
    model = joblib.load(model_file)
    scaler = joblib.load(model_scaler)
    feature_names = joblib.load(model_features)

    # Load new residue data
    df_new = pd.read_csv(input_csv)

    # Save residue identifiers
    missing_id_cols = [c for c in id_columns if c not in df_new.columns]
    if missing_id_cols:
        raise ValueError(f"Missing ID columns in input CSV: {missing_id_cols}")

    residue_info = df_new[list(id_columns)].copy()

    # Same categorical preprocessing as training
    df_new = pd.get_dummies(
        df_new,
        columns=["ss_simple", "resn"],
        drop_first=True
    )

    # Match training feature columns exactly
    X_new = df_new.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Drop rows with NaN values
    nan_mask = X_new.isna().any(axis=1)
    n_nan = nan_mask.sum()

    if n_nan > 0:
        print(f"Dropping {n_nan} row(s) containing NaN values:")
        print(residue_info.loc[nan_mask])

        X_new = X_new.loc[~nan_mask].reset_index(drop=True)
        residue_info = residue_info.loc[~nan_mask].reset_index(drop=True)
    else:
        print("No NaN values found. No rows dropped.")

    # Scale using training scaler
    X_new_scaled = scaler.transform(X_new)

    # Logistic regression residue scores = probability of class 1
    residue_scores = model.predict_proba(X_new_scaled)[:, 1]

    # Save output
    df_output = residue_info.copy()
    df_output["residue_score"] = residue_scores

    df_output.to_csv(output_csv, index=False)

    print(f"Saved residue scores to: {output_csv}")

    return df_output