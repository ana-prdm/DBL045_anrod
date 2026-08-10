import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

#import functions
from .utils import update_dataset

def run_flexibility(pdb_file, input_type, out_csv):
    
    """
    Adds or updates a per-residue flexibility column in the existing dataset CSV.

    Flexibility source:
    - X-ray: mean B-factor
    - AlphaFold: 100 - pLDDT (higher = more flexible)

    Matching is done on:
        pdb, chain, resi, resn

    Parameters:
        pdb_file (str or Path): Structure file
        input_type (str): "X-ray" or "AlphaFold"
        dataset_csv (str or Path): Existing dataset CSV to update

    Returns:
        pd.DataFrame: Updated dataset
    """

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("target", str(pdb_file))

    residues_flex = {}

    if input_type in ["X-ray", "AlphaFold"]:
        for model in structure:
            for chain in model:
                for residue in chain:
                    # Skip heteroatoms/water 
                    if residue.id[0] != " ":
                        continue

                    resn = residue.get_resname().upper()
                    resi = residue.id[1]

                    key = (chain.id, resi, resn)

                    b_factors = [atom.get_bfactor() for atom in residue]
                    mean_b = np.mean(b_factors)

                    if input_type == "AlphaFold":
                        # pLDDT → inverse flexibility
                        mean_b = 100 - mean_b

                    residues_flex[key] = round(mean_b, 3)

    # Build dataframe

    rows = []

    for (chain, resi, resn), flex in residues_flex.items():
        rows.append({
            "target_id": pdb_file.stem,
            "chain": chain,
            "resi": resi,
            "resn": resn,
            "flexibility": flex
        })

    flex_df = pd.DataFrame(rows)

    # Load  dataset
    dataset_df = pd.read_csv(out_csv)

    dataset_df.columns = dataset_df.columns.str.strip()

    dataset_df = dataset_df[
        dataset_df["resn"] != "resn"
    ]

    if "flexibility" not in dataset_df.columns:
        dataset_df["flexibility"] = np.nan


    # Update with flexibility
    dataset_df = update_dataset(
        dataset_df,
        flex_df,
        ["flexibility"]
    )


    # Save
    dataset_df.to_csv(out_csv, index=False)

    print(f"✅ Flexibility added to {out_csv}")

    return dataset_df