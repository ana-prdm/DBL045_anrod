import yaml
from pathlib import Path
from datetime import datetime

# import pipeline steps
from ._01_SASA import run_sasa
from ._02_sec_structure import run_ss
from ._03_flexibility import run_flexibility
from ._04_neighbors import run_neighbors
from ._05_hydrophobicity import run_hydrophobicity
from ._06_polarity import run_polarity
from ._07_weighing import run_feature_weigh
from ._08_n_features import run_nfeatures
from ._09_interface import run_interface
from ._10_binding import run_binding
from ._11_interface_stats import run_interface_stats

def run_residue_data(
    target_dir,
    complex_dir,
    binding_csv,
    interface_data_csv,
    out_csv,
    config,
):
    """
    Build residue-level model dataset from target and complex structures.
    """

    target_dir = Path(target_dir)
    complex_dir = Path(complex_dir)
    binding_csv = Path(binding_csv)
    interface_data_csv = Path(interface_data_csv)
    out_csv = Path(out_csv)

    # ==========================================================
    # Residue-level calculations per target
    # ==========================================================

    for pdb_file in target_dir.glob("*.pdb"):

        pdb_name = pdb_file.stem
        print(f"\nProcessing {pdb_name}")

        try:

            # --- 1. SASA ---
            print("Running SASA calculation...")
            run_sasa(
                pdb_file=pdb_file,
                out_csv=out_csv,
                surface_threshold=config["sasa"]["surface_threshold"],
            )

            # --- 2. Secondary structure ---
            print("Running secondary structure assignment...")
            run_ss(
                pdb_file=pdb_file,
                out_csv=out_csv,
            )

            # --- 3. Flexibility ---
            print("Running flexibility calculation...")
            run_flexibility(
                pdb_file=pdb_file,
                input_type=config["flexibility"]["input_type"],
                out_csv=out_csv,
            )

            # --- 4. Neighbors ---
            print("Finding neighbors...")
            run_neighbors(
                pdb_file=pdb_file,
                out_csv=out_csv,
                cutoff=config["neighbors"]["n_cutoff"]
            )

            print(f"Finished {pdb_name}")

        except Exception as e:
                import traceback
                print(f"Error processing {pdb_name}: {e}")
                traceback.print_exc()

    # ==========================================================
    # Dataset-wide calculations
    # ==========================================================

    print("Running hydrophobicity calculation...")
    run_hydrophobicity(
        out_csv=out_csv,
    )

    print("Running polarity calculation...")
    run_polarity(
        out_csv=out_csv,
    )

    print("Weighing features...")
    run_feature_weigh(
        out_csv=out_csv,
    )

    print("Calculating neighborhood features...")
    run_nfeatures(
        out_csv=out_csv,
        id_col="target_id",
        resid_col="resi",
        neighbors_col="neighbors",
    )

    #Y calculation
   
    for pdb_file in complex_dir.glob("*.pdb"):
        pdb_name = pdb_file.stem
        print(f"\n Processing {pdb_name}")

        try:
            print("Calculating interface data...")
            run_interface(
                    pdb_file=pdb_file,
                    data_csv=binding_csv,
                    out_csv=interface_data_csv,
                    cutoff=config["interface"]["a_cutoff"]
            )

        except Exception as e:
            print(f"Error processing {pdb_name}: {e}")

    
    print("Calculating binding data...")
    run_binding(
        out_csv=interface_data_csv,
        data_csv=binding_csv,
    )

    #--- 11. Interface stats
    run_interface_stats(
                in_csv=interface_data_csv, 
                out_csv=out_csv,
    )
    
    print("\nModel dataset generation complete.")
