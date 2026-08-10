# Calculate per-residue hydrophobicity using Kyte-Doolittle scale
import pandas as pd

kyte_doolittle = {
    'ALA': 1.8, 'CYS': 2.5, 'ASP': -3.5, 'GLN': -3.5, 'PHE': 2.8,
    'GLY': -0.4, 'HIS': -3.2, 'ILE': 4.5, 'LYS': -3.9, 'LEU': 3.8,
    'MET': 1.9, 'ASN': -3.5, 'PRO': -1.6, 'GLU': -3.5, 'ARG': -4.5,
    'SER': -0.8, 'THR': -0.7, 'VAL': 4.2, 'TRP': -0.9, 'TYR': -1.3
}

def run_hydrophobicity(out_csv):
    """
    Adds or updates a hydrophobicity column in the dataset CSV
    based on the residue identity in 'resn'.

    Parameters:
        dataset_csv (str or Path): Path to existing dataset CSV

    Returns:
        pd.DataFrame: Updated dataframe
    """

    # Load dataset
    df = pd.read_csv(out_csv)

    # Normalize residue names and map hydrophobicity
    df["hydrophobicity"] = (
        df["resn"].str.upper()
        .map(kyte_doolittle)
        .fillna(0)   # Unknown residues get 0
    )

    # Save updated dataset 
    df.to_csv(out_csv, index=False)

    print(f"✅ Hydrophobicity added to {out_csv}")

    return df
