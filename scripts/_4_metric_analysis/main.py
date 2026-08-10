import yaml
from pathlib import Path
from datetime import datetime

# import pipeline steps
from _5_cluster_metrics.main import run_metrics_model

def main():

    # --- 0. Load config ---

    with open("config.yaml") as f:
        config = yaml.safe_load(f)


    # --- 0.1 Set paths and make output folder ---

    #input targets
    target_dir = Path("inputs/target_dir")

    #output folder
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_dir = Path(f"outputs/output_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n Output folder: {output_dir}")

    patch_csv = output_dir/"patches.csv"

    # --- 5. Run design strategy defining module ---

    binder_metrics_data = Path("inputs/filtered.csv")
    cluster_matrix_csv =output_dir/"cluster_matrix.csv"
    binder_clusters_csv=output_dir/"binder_clusters.csv"
    all_results_csv = output_dir/"all_metrics.csv"
    best_results_csv = output_dir/"best_metrics.csv"
    
    run_metrics_model(
        patch_csv = patch_csv,
        cluster_matrix = cluster_matrix_csv,
        binder_csv = binder_metrics_data,
        binder_clusters = binder_clusters_csv,
        all_results_out =  all_results_csv,
        best_results_out =  best_results_csv
        )


if __name__ == "__main__":
    main()
    