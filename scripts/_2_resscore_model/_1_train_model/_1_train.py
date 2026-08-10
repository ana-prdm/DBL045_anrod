import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import GroupKFold, StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


def safe_roc_auc(y_true, y_prob):
    """Return ROC-AUC only if both classes are present."""
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)


def safe_average_precision(y_true, y_prob):
    """Return AP only if both classes are present."""
    if len(np.unique(y_true)) < 2:
        return np.nan
    return average_precision_score(y_true, y_prob)


def train_residue_model(
    input_csv,
    model_file,
    scaler_file,
    feature_file,
    results_csv=None,
    weights_csv=None,
    lambda_grid=None,
    K_outer=5,
    K_inner=3,
    use_groups=False,
    random_state=11
):
    """
    Train residue interface classification model.

    Target:
        1 = residue was ever observed in a true binder interface
        0 = residue was never observed in a true binder interface

    Important:
        Sample weights use only class balancing.
        They do NOT use total_obs, because repeated appearance may reflect
        binder sampling rather than true residue importance.
    """

    # ==================================================
    # LOAD DATA
    # ==================================================
    df = pd.read_csv(input_csv)

    # ==================================================
    # TARGET
    # ==================================================
    df["total_obs"] = (
        df["count_true_binder_interface"]
        + df["count_false_bind"]
        + df["count_both_false"]
        + df["count_no_interface"]
    )

    df["interface_label"] = (
        df["count_true_binder_interface"] > 0
    ).astype(int)

    print("Positive fraction:")
    print(df["interface_label"].mean())

    # ==================================================
    # ENCODE CATEGORICALS
    # ==================================================
    df = pd.get_dummies(
        df,
        columns=["ss_simple", "resn"],
        drop_first=True
    )

    # ==================================================
    # FEATURES
    # ==================================================
    drop_cols = [
        "target_id",
        "chain",
        "resi",
        "neighbors",
        "count_true_binder_interface",
        "count_false_bind",
        "count_both_false",
        "count_no_interface",
        "total_obs",
        "interface_label"
    ]

    X = df.drop(columns=drop_cols)
    y = df["interface_label"]

    # ==================================================
    # DROP SAMPLES WITH NaN
    # ==================================================
    nan_mask = X.isna().any(axis=1) | y.isna()
    n_nan = nan_mask.sum()

    if n_nan > 0:
        print(f"Dropping {n_nan} row(s) containing NaN values:")
        id_cols = [c for c in ["target_id", "chain", "resi"] if c in df.columns]
        print(df.loc[nan_mask, id_cols])

        df = df.loc[~nan_mask].reset_index(drop=True)
        X = X.loc[~nan_mask].reset_index(drop=True)
        y = y.loc[~nan_mask].reset_index(drop=True)
    else:
        print("No NaN values found. No rows dropped.")

    feature_names = list(X.columns)

    groups = df["target_id"].values
    X = X.values
    y = y.values

    # ==================================================
    # LAMBDA GRID
    # ==================================================
    if lambda_grid is None:
        lambda_grid = np.logspace(-4, 4, 20)

    lambda_grid = np.array(lambda_grid)

    # ==================================================
    # CROSS-VALIDATION SETUP
    # ==================================================
    if use_groups:
        print("Using GroupKFold: proteins kept separate between folds.")
        CV_outer = GroupKFold(n_splits=K_outer)
        CV_inner = GroupKFold(n_splits=K_inner)

        outer_split = CV_outer.split(X, y, groups)
    else:
        print("Using StratifiedKFold: residues split randomly but class ratio preserved.")
        CV_outer = StratifiedKFold(
            n_splits=K_outer,
            shuffle=True,
            random_state=random_state
        )
        CV_inner = StratifiedKFold(
            n_splits=K_inner,
            shuffle=True,
            random_state=random_state
        )

        outer_split = CV_outer.split(X, y)

    Error_test = np.zeros(K_outer)
    Accuracy_test = np.zeros(K_outer)
    F1_test = np.zeros(K_outer)
    AUC_test = np.zeros(K_outer)
    AP_test = np.zeros(K_outer)
    selected_lambda = np.zeros(K_outer)

    # ==================================================
    # OUTER CV
    # ==================================================
    for k_outer, (train_index, test_index) in enumerate(outer_split):

        print(f"\nOuter fold {k_outer + 1}/{K_outer}")

        X_train_outer = X[train_index]
        y_train_outer = y[train_index]

        X_test_outer = X[test_index]
        y_test_outer = y[test_index]

        groups_train_outer = groups[train_index]

        inner_scores = np.zeros(len(lambda_grid))

        # ==================================================
        # INNER CV FOR MODEL SELECTION
        # ==================================================
        for l, lam in enumerate(lambda_grid):

            fold_scores = []

            if use_groups:
                inner_split = CV_inner.split(
                    X_train_outer,
                    y_train_outer,
                    groups_train_outer
                )
            else:
                inner_split = CV_inner.split(
                    X_train_outer,
                    y_train_outer
                )

            for train_inner, val_inner in inner_split:

                X_train_inner = X_train_outer[train_inner]
                y_train_inner = y_train_outer[train_inner]

                X_val_inner = X_train_outer[val_inner]
                y_val_inner = y_train_outer[val_inner]

                # Scale inside fold
                scaler = StandardScaler()
                X_train_inner_scaled = scaler.fit_transform(X_train_inner)
                X_val_inner_scaled = scaler.transform(X_val_inner)

                # Class-balanced sample weights only
                weights = compute_sample_weight(
                    class_weight="balanced",
                    y=y_train_inner
                )

                model = LogisticRegression(
                    C=1 / lam,
                    max_iter=10000,
                    solver="lbfgs"
                )

                model.fit(
                    X_train_inner_scaled,
                    y_train_inner,
                    sample_weight=weights
                )

                y_val_prob = model.predict_proba(X_val_inner_scaled)[:, 1]

                ap = safe_average_precision(y_val_inner, y_val_prob)
                fold_scores.append(ap)

            inner_scores[l] = np.nanmean(fold_scores)

        # Best lambda = highest AP
        best_lambda = lambda_grid[np.nanargmax(inner_scores)]
        selected_lambda[k_outer] = best_lambda

        print("Selected lambda:", best_lambda)

        # ==================================================
        # TRAIN FINAL MODEL FOR THIS OUTER FOLD
        # ==================================================
        scaler = StandardScaler()
        X_train_outer_scaled = scaler.fit_transform(X_train_outer)
        X_test_outer_scaled = scaler.transform(X_test_outer)

        weights_outer = compute_sample_weight(
            class_weight="balanced",
            y=y_train_outer
        )

        final_model = LogisticRegression(
            C=1 / best_lambda,
            max_iter=10000,
            solver="lbfgs"
        )

        final_model.fit(
            X_train_outer_scaled,
            y_train_outer,
            sample_weight=weights_outer
        )

        y_pred = final_model.predict(X_test_outer_scaled)
        y_prob = final_model.predict_proba(X_test_outer_scaled)[:, 1]

        Error_test[k_outer] = np.mean(y_pred != y_test_outer)
        Accuracy_test[k_outer] = accuracy_score(y_test_outer, y_pred)
        F1_test[k_outer] = f1_score(y_test_outer, y_pred, zero_division=0)
        AUC_test[k_outer] = safe_roc_auc(y_test_outer, y_prob)
        AP_test[k_outer] = safe_average_precision(y_test_outer, y_prob)

        print(f"Test Accuracy: {Accuracy_test[k_outer]:.4f}")
        print(f"Test F1: {F1_test[k_outer]:.4f}")
        print(f"Test ROC-AUC: {AUC_test[k_outer]:.4f}")
        print(f"Test Average Precision: {AP_test[k_outer]:.4f}")

    # ==================================================
    # RESULTS
    # ==================================================
    print("\n===== Nested CV Results =====")

    print(f"Average test error: {np.nanmean(Error_test):.4f}")
    print(f"Std test error: {np.nanstd(Error_test):.4f}")

    print(f"\nAverage Accuracy: {np.nanmean(Accuracy_test):.4f}")
    print(f"Std Accuracy: {np.nanstd(Accuracy_test):.4f}")

    print(f"\nAverage F1: {np.nanmean(F1_test):.4f}")
    print(f"Std F1: {np.nanstd(F1_test):.4f}")

    print(f"\nAverage ROC-AUC: {np.nanmean(AUC_test):.4f}")
    print(f"Std ROC-AUC: {np.nanstd(AUC_test):.4f}")

    print(f"\nAverage Precision: {np.nanmean(AP_test):.4f}")
    print(f"Std Average Precision: {np.nanstd(AP_test):.4f}")

    print("\nSelected lambdas per fold:")
    print(selected_lambda)

        # ==================================================
    # SAVE CROSS-VALIDATION RESULTS
    # ==================================================
    if results_csv is not None:

        # Per-fold metrics
        fold_results = pd.DataFrame({
            "fold": np.arange(1, K_outer + 1),
            "lambda": selected_lambda,
            "error": Error_test,
            "accuracy": Accuracy_test,
            "f1": F1_test,
            "roc_auc": AUC_test,
            "average_precision": AP_test
        })

        # Summary statistics
        summary = pd.DataFrame({
            "metric": [
                "error",
                "accuracy",
                "f1",
                "roc_auc",
                "average_precision"
            ],
            "mean": [
                np.nanmean(Error_test),
                np.nanmean(Accuracy_test),
                np.nanmean(F1_test),
                np.nanmean(AUC_test),
                np.nanmean(AP_test)
            ],
            "std": [
                np.nanstd(Error_test),
                np.nanstd(Accuracy_test),
                np.nanstd(F1_test),
                np.nanstd(AUC_test),
                np.nanstd(AP_test)
            ]
        })

        # Write both tables to one CSV
        with open(results_csv, "w") as f:
            f.write("# Per-fold results\n")
            fold_results.to_csv(f, index=False)

            f.write("\n# Summary statistics\n")
            summary.to_csv(f, index=False)

        print(f"\nSaved CV results to {results_csv}")

    # ==================================================
    # TRAIN FINAL MODEL ON FULL DATA
    # ==================================================
    best_lambda_final = np.median(selected_lambda)

    print("\nFinal lambda used:", best_lambda_final)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    weights_full = compute_sample_weight(
        class_weight="balanced",
        y=y
    )

    final_model = LogisticRegression(
        C=1 / best_lambda_final,
        max_iter=10000,
        solver="lbfgs"
    )

    final_model.fit(
        X_scaled,
        y,
        sample_weight=weights_full
    )

    # ==================================================
    # FEATURE IMPORTANCE
    # ==================================================
    coefficients = pd.Series(
        final_model.coef_[0],
        index=feature_names
    )

        # ==================================================
    # SAVE MODEL WEIGHTS / COEFFICIENTS
    # ==================================================
    if weights_csv is not None:
        weights_df = pd.DataFrame({
            "feature": feature_names,
            "coefficient": final_model.coef_[0],
            "abs_coefficient": np.abs(final_model.coef_[0])
        })

        weights_df = weights_df.sort_values(
            by="abs_coefficient",
            ascending=False
        )

        weights_df.to_csv(weights_csv, index=False)

        print(f"\nSaved readable model weights to {weights_csv}")

    print("\nTop positive binding predictors:")
    print(coefficients.sort_values(ascending=False).head(10))

    print("\nTop negative binding predictors:")
    print(coefficients.sort_values().head(10))

    # ==================================================
    # SAVE
    # ==================================================
    joblib.dump(final_model, model_file)
    joblib.dump(scaler, scaler_file)
    joblib.dump(feature_names, feature_file)

    print("\nSaved model")

    return final_model, scaler, feature_names