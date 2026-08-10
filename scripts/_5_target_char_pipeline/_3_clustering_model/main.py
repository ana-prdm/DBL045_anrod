import yaml
from pathlib import Path
from datetime import datetime

# import pipeline steps
from _1_find_patches.main import run_patches
from _2_train_model.main import run_model

def main():

    # --- 0. Load config ---
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    # --- 0.1 Set paths and make output folder ---

    #input targets
    target_dir = Path("inputs/target_dir")
    res_scores_csv = Path("inputs/res_scores.csv")
    res_data_csv = Path("inputs/res_data.csv")

    #output folder
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_dir = Path(f"outputs/output_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n Output folder: {output_dir}")

    #output files

    patch_csv = output_dir/"patches.csv"
    patch_data_csv = output_dir/"patch_data.csv"
    cluster_output_csv=output_dir/"cluster_output.csv"
    cluster_profiles_csv=output_dir/"cluster_profiles.csv"
    feature_importance_csv=output_dir/"feature_importance.csv"

    # --- 3. Run patch identification and characterisation module ---

    run_patches(
        score_csv=res_scores_csv,
        pdb_dir=target_dir,
        patch_csv=patch_csv,
        config=config,
        res_data_csv=res_data_csv,
        patch_feature_csv=patch_data_csv
    )

    # --- 4. Run interaction patch classification module ---

    run_model(        
        feature_csv=patch_data_csv,
        cluster_output_csv=cluster_output_csv,
        cluster_summary_csv=cluster_profiles_csv,
        feature_importance_csv=feature_importance_csv,
        output_dir=output_dir,
        config=config
    )

    # --- 5. Run design strategy defining module ---

if __name__ == "__main__":
    main()
    