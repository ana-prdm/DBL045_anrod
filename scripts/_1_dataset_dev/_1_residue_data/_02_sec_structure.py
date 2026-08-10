import os
import tempfile
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.DSSP import DSSP

#import functions
from .utils import update_dataset

#map aminoacids to dssp labels
aa_map = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "E": "GLU", "Q": "GLN", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL"
}

#simplify ss
HELIX = {'H', 'G', 'I'}
SHEET = {'E', 'B'}

def run_ss(
    pdb_file,
    out_csv,
    model_index=0,
    ):

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("prot", pdb_file)
    model = structure[model_index]

    # --- Read PDB ---
    with open(pdb_file) as f:
        pdb_lines = f.readlines()

    # --- KEEP ONLY ATOM ---
    pdb_lines_filtered = [
        line
        for line in pdb_lines
        if line.startswith(("ATOM"))
    ]

    if not pdb_lines_filtered:
        raise ValueError("No atoms left after removing specified chain.")

    # --- Ensure TER / END lines ---
    if not any(line.startswith("TER") for line in pdb_lines_filtered):
        pdb_lines_filtered.append("TER\n")
    if not any(line.startswith("END") for line in pdb_lines_filtered):
        pdb_lines_filtered.append("END\n")

    # --- Write temp PDB ---
    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as tmp:
        tmp.writelines(pdb_lines_filtered)
        tmp_pdb = tmp.name

    try:
        try:
            dssp = DSSP(model, tmp_pdb, dssp="mkdssp")
        except Exception as e:
            print(f"⚠️ DSSP failed: {e}")
            print("Retrying with filtered ATOM only ")

            pdb_lines_atom_only = [
                line for line in pdb_lines_filtered
                if line.startswith("ATOM") or line.startswith("HETATM")
            ]

            with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as tmp2:
                tmp2.writelines(pdb_lines_atom_only)
                tmp_pdb = tmp2.name

            dssp = DSSP(model, tmp_pdb, dssp="mkdssp")

        rows = []

        for key in dssp.keys():
            chain_id, res_id = key
            resi = res_id[1]

            aa = dssp[key][1]
            ss = dssp[key][2]

            if not ss or ss == " ":
                ss = "C"

            if ss in HELIX:
                ss_simple = "H"
            elif ss in SHEET:
                ss_simple = "B"
            else:
                ss_simple = "C"

            res_name = aa_map.get(aa, aa)

            rows.append({
                "target_id": pdb_file.stem,
                "chain": chain_id,
                "resi": resi,
                "resn": res_name,
                "ss_simple": ss_simple,
            })

        df = pd.DataFrame(rows)
        
        # Load dataset
        dataset_df = pd.read_csv(out_csv)

        #Update data
        dataset_df = update_dataset(
            dataset_df,
            df,
            ["ss_simple"]
        )

        dataset_df.to_csv(out_csv, index=False)

        print(f"✅ DSSP saved to {out_csv}")

        return dataset_df

    finally:
        os.remove(tmp_pdb)
        
