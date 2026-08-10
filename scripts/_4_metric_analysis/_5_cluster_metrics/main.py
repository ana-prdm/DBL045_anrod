from ._1_handle_data import target_cluster_matrix
from ._2_model import metrics_per_cluster

def run_metrics_model(
        patch_csv,
        cluster_matrix,
        binder_csv,
        binder_clusters,
        all_results_out,
        best_results_out):

    target_cluster_matrix(
        patch_csv,
        cluster_matrix,
        binder_csv,
        binder_clusters
    )

    metrics_per_cluster(
        binder_clusters,
        all_results_out,
        best_results_out,
    )


