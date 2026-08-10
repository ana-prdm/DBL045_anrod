import yaml
from pathlib import Path
from datetime import datetime

# import pipeline steps
from _2_residue_scoring.main import run_residue_score

def main():

    # --- 2. Set paths and make output folder ---
    # --- Residue scoring model parameters
    input_dir = Path("inputs/_2_res_score")

    residue_score_model = input_dir/"residue_score_model.pkl"
    residue_scaler = input_dir/"residue_scaler.pkl"
    model_features = input_dir/"feature_names.pkl"

    # --- Input ---
    residue_data_csv = input_dir/"residue_data_gal_af2.csv"

    # --- Output folder ---
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_dir = Path(f"outputs/output_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n Output folder: {output_dir}")

    # --- Output ---
    res_scores_csv = output_dir/"res_scores.csv"

    
    # --- 3. Run residue scoring module ---

    run_residue_score(
        input_csv=residue_data_csv,
        output_csv=res_scores_csv,
        model_file=residue_score_model,
        model_scaler=residue_scaler,
        model_features=model_features,
    )

if __name__ == "__main__":
    main()