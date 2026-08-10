#Calculate the SASA for every residue in a protein
#Calculate relSASA
#DEtermine wether residues are surface or not

import freesasa
import pandas as pd

#Dictionary with max SASA values per amino acid
max_acc = {
    "ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167,
    "GLN": 225, "GLU": 223, "GLY": 104, "HIS": 224, "ILE": 197,
    "LEU": 201, "LYS": 236, "MET": 224, "PHE": 240, "PRO": 159,
    "SER": 155, "THR": 172, "TRP": 285, "TYR": 263, "VAL": 174
}

#Function to calculate SASA, relSASA and Surface
def run_sasa(pdb_file, out_csv, surface_threshold):

    structure = freesasa.Structure(str(pdb_file))
    result = freesasa.calc(structure)       #atom SASA

    areas = result.residueAreas()           #res SASA
    residues = []

    for chain, chain_data in areas.items():
        for resi, res_data in chain_data.items():
            #Get AA type
            resn = res_data.residueType.upper()
            #Absolute SASA of res
            total_sasa = res_data.total 

            #Calculate relSASA
            max_sasa = max_acc.get(resn, 200)
            rel_sasa = min(total_sasa / max_sasa, 1.0)

            #Define surface residues
            surface = 1 if rel_sasa >= surface_threshold else 0

            #Save
            residues.append({
                "target_id": pdb_file.stem,
                "chain": chain,
                "resi": int(resi),
                "resn": resn,
                "total_sasa": round(total_sasa, 3),
                "rel_sasa": round(rel_sasa, 3),
                "surface": surface
            })

    # Make dataframe
    df = pd.DataFrame(residues)
    df_surface = df[df["surface"] == 1]
    
    columns = ["target_id", "chain", "resi", "resn", "total_sasa", "rel_sasa"]
    df_surface = df_surface[columns]

    df_surface.to_csv(
        out_csv,
        mode="a",
        header=not pd.io.common.file_exists(out_csv),
        index=False
    )

    print(f"✅ Surface residues saved to {out_csv}")

    return df_surface
