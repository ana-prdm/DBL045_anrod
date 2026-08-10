import yaml
from pathlib import Path
from datetime import datetime

# import pipeline steps
from _1_train_model.main import run_model

def main():

    # --- 0. Load config ---
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    # --- 0.1 Set paths and folders ---

    #output folder
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_dir = Path(f"outputs/output_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n Output folder: {output_dir}")

    #input files
    resscores_csv = "inputs/feature_data.csv"

    #output model files
    residue_score_model = output_dir/"residue_score_model.pkl"
    residue_scaler = output_dir/"residue_scaler.pkl"
    model_features = output_dir/"feature_names.pkl"
    cv_results_csv = output_dir/"cv_results.csv"
    model_weights_csv = output_dir/"model_weights.csv"
    

    # --- 1. Run residue scoring model ---

    run_model(
        input_csv=resscores_csv,
        model_file=residue_score_model,
        scaler_file=residue_scaler,
        feature_file=model_features,
        results_csv=cv_results_csv,
        weights_csv=model_weights_csv,
        config=config
    )
    

if __name__ == "__main__":
    main()
    