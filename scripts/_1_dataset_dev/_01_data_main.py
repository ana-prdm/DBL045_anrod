import yaml
from pathlib import Path
from datetime import datetime

# import pipeline steps
from _1_residue_data.main import run_residue_data

def main():

    # --- 0. Load config ---
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    #Set other variables

    # --- 0.1 Set paths and folders ---
    #inputs
    target_dir = Path("inputs/target_pdbs")
    complex_dir = Path("inputs/complex_pdbs")
    binding_csv = "inputs/binding_data.csv"

    #output folder
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_dir = Path(f"outputs/output_data_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n Output folder: {output_dir}")

    #output files
    interface_data_csv = output_dir/"interface_data.csv"
    resscores_csv = output_dir/"res_scores.csv"    

    # --- 1. Run target characterisation module ---

    print("Target dir:", target_dir.resolve())
    print("Target dir exists:", target_dir.exists())
    print("Number of target pdbs:", len(list(target_dir.glob("*.pdb"))))

    print("Complex dir:", complex_dir.resolve())
    print("Complex dir exists:", complex_dir.exists())
    print("Number of complex pdbs:", len(list(complex_dir.glob("*.pdb"))))

    run_residue_data(
        target_dir=target_dir,
        complex_dir=complex_dir,
        binding_csv=binding_csv,
        interface_data_csv=interface_data_csv,
        out_csv=resscores_csv,
        config=config,
    )    

if __name__ == "__main__":
    main()
    