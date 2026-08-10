import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def metrics_per_cluster(
    binder_clusters,
    all_results_out,
    best_results_out,
    binder_col="binder",
    cluster_prefix="cluster",
    ignore_cols=("binder_id", "target_id", "binder"),
    min_positive=2,
    min_negative=2,
):
    """
    Evaluate which numeric metric best predicts binder True/False per cluster.

    Parameters
    ----------
    csv_file : str
        Path to merged CSV file.
    binder_col : str
        Column containing True/False binder labels.
    cluster_prefix : str
        Prefix used for cluster columns, e.g. cluster0, cluster1.
    ignore_cols : tuple
        Columns to exclude from metric testing.
    min_positive : int
        Minimum number of binder=True rows required in a cluster.
    min_negative : int
        Minimum number of binder=False rows required in a cluster.

    Returns
    -------
    all_results : pandas.DataFrame
        ROC AUC and best threshold for every metric in every cluster.
    best_per_cluster : pandas.DataFrame
        Best metric for each cluster, ranked by ROC AUC.
    """

    df = pd.read_csv(binder_clusters)

    # Convert binder labels to boolean/int safely
    if df[binder_col].dtype == object:
        df[binder_col] = (
            df[binder_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"true": True, "false": False, "1": True, "0": False})
        )

    df = df.dropna(subset=[binder_col])
    df[binder_col] = df[binder_col].astype(bool)

    cluster_cols = [
        col for col in df.columns
        if col.startswith(cluster_prefix)
    ]

    metric_cols = [
        col for col in df.columns
        if col not in ignore_cols
        and col not in cluster_cols
        and pd.api.types.is_numeric_dtype(df[col])
    ]

    results = []

    for cluster_col in cluster_cols:
        cluster_df = df[df[cluster_col] == 1].copy()

        n_total = len(cluster_df)
        n_positive = int(cluster_df[binder_col].sum())
        n_negative = n_total - n_positive

        if n_positive < min_positive or n_negative < min_negative:
            continue

        y_true = cluster_df[binder_col].astype(int)

        for metric in metric_cols:
            metric_df = cluster_df[[binder_col, metric]].dropna()

            if metric_df[metric].nunique() < 2:
                continue

            y = metric_df[binder_col].astype(int)
            x = metric_df[metric].astype(float)

            try:
                auc_raw = roc_auc_score(y, x)
            except ValueError:
                continue

            # If AUC < 0.5, lower metric values predict binders better.
            # Flip score direction so reported AUC is always >= 0.5.
            if auc_raw >= 0.5:
                auc = auc_raw
                score = x
                direction = "higher"
            else:
                auc = 1 - auc_raw
                score = -x
                direction = "lower"

            fpr, tpr, thresholds = roc_curve(y, score)
            youden_j = tpr - fpr
            best_idx = np.argmax(youden_j)

            best_score_threshold = thresholds[best_idx]

            # Convert threshold back to original metric scale
            if direction == "higher":
                threshold = best_score_threshold
                rule = f"{metric} >= {threshold:.6g}"
            else:
                threshold = -best_score_threshold
                rule = f"{metric} <= {threshold:.6g}"

            results.append({
                "cluster": cluster_col,
                "metric": metric,
                "roc_auc": auc,
                "raw_roc_auc": auc_raw,
                "better_when": direction,
                "threshold": threshold,
                "rule": rule,
                "tpr_at_threshold": tpr[best_idx],
                "fpr_at_threshold": fpr[best_idx],
                "youden_j": youden_j[best_idx],
                "n_total": n_total,
                "n_binder_true": n_positive,
                "n_binder_false": n_negative,
            })

    all_results = pd.DataFrame(results)

    if all_results.empty:
        best_per_cluster = pd.DataFrame()
    else:
        all_results = all_results.sort_values(
            ["cluster", "roc_auc", "youden_j"],
            ascending=[True, False, False]
        )

        best_per_cluster = (
            all_results
            .sort_values(["cluster", "roc_auc", "youden_j"], ascending=[True, False, False])
            .groupby("cluster", as_index=False)
            .first()
        )

    all_results.to_csv(all_results_out, index=False)
    best_per_cluster.to_csv(best_results_out, index=False)