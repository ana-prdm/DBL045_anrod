import yaml
from pathlib import Path
from datetime import datetime

# import pipeline steps
from _1_residue_data.main import run_residue_data


def main():

    # --- 1. Load config ---
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    # --- 2. Set paths ---
    #input targets
    target_dir = Path("inputs/_1_data/")

    #output folder
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_dir = Path(f"outputs/output_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n Output folder: {output_dir}")

    #output files
    residue_data_csv = output_dir/"residue_data.csv"

    # --- 3. Run target characterisation module ---

    run_residue_data(
        target_dir=target_dir,
        out_csv=residue_data_csv,
        config=config,
    ) 

if __name__ == "__main__":
    main()
    