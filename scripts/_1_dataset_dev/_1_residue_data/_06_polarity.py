import pandas as pd

HOPP_WOODS = {
    "ALA": -0.5, "ARG": 3.0, "ASN": 0.2, "ASP": 3.0, "CYS": -1.0,
    "GLN": 0.2, "GLU": 3.0, "GLY": 0.0, "HIS": -0.5, "ILE": -1.8,
    "LEU": -1.8, "LYS": 3.0, "MET": -1.3, "PHE": -2.5, "PRO": 0.0,
    "SER": 0.3, "THR": -0.4, "TRP": -3.4, "TYR": -2.3, "VAL": -1.5
}

CHARGE = {"ARG": 1, "LYS": 1, "HIS": 0.5, "ASP": -1, "GLU": -1}

HBONDS = {
    "ARG": 3, "ASN": 2, "ASP": 2, "GLN": 2, "GLU": 2, "HIS": 1,
    "LYS": 1, "SER": 1, "THR": 1, "TYR": 1
}

def run_polarity(out_csv):
    """
    Computes per-residue polarity features:
      - Hopp-Woods hydrophilicity
      - charge
      - H-bond capacity
    """

    # Load dataset
    df = pd.read_csv(out_csv)

    residues = (df["resn"].str.upper())

    # Normalize residue names and map hydrophobicity
    df["hopp_woods"] = residues.map(HOPP_WOODS).fillna(0)
    df["charge"] = residues.map(CHARGE).fillna(0)
    df["hbonds"] = residues.map(HBONDS).fillna(0)

    # Save updated dataset in-place
    df.to_csv(out_csv, index=False)

    print(f"✅ Polarity features added to {out_csv}")

    return df
