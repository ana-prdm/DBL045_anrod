# main.py

from pathlib import Path

from ._1_clustering import run_clustering


def run_model(
        feature_csv,
        cluster_output_csv,
        cluster_summary_csv,
        feature_importance_csv,
        output_dir,
        config
):

    # =====================================================
    # Step 1
    # Discover clusters
    # =====================================================

    print("\n" + "="*60)
    print("STEP 1: PCA + CLUSTERING")
    print("="*60)

    run_clustering(
        feature_csv,
        cluster_output_csv,
        cluster_summary_csv,
        feature_importance_csv, 
        output_dir,
        max_clusters=config["classification"]["max_clusters"],
        variance_threshold=config["classification"]["variance_threshold"],
        method=config["classification"]["method"],
        n_clusters=config["classification"]["n_clusters"],
        run_hdbscan_diagnostic=config["classification"]["run_hdbscan_diagnostic"],
        check_stability=config["classification"]["check_stability"]
    )

    print("\nPipeline complete.")

