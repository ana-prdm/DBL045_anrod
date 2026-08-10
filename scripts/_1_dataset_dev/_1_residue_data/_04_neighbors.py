# _07_neighbors.py

import os
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch

#import functions
from .utils import update_dataset

def run_neighbors(
    pdb_file,
    out_csv,
    cutoff,
    model_index=0
):

    dataset_df = pd.read_csv(out_csv)

    pdb_name = os.path.splitext(os.path.basename(pdb_file))[0]

    if "target_id" not in dataset_df.columns:
        raise KeyError(
            f"'target_id' column missing. Available columns: {dataset_df.columns.tolist()}"
        )

    pdb_df = dataset_df[dataset_df["target_id"] == pdb_name].copy()

    if pdb_df.empty:
        print(f"⚠️ No matching rows found in dataset for {pdb_name}, skipping.")
        return

    required_cols = {"chain", "resi"}

    if not required_cols.issubset(pdb_df.columns):
        raise ValueError(
            f"CSV must contain columns {required_cols}, found {pdb_df.columns.tolist()}"
        )

    pdb_df["resi"] = pdb_df["resi"].astype(int)

    valid_residues = set(zip(pdb_df["chain"], pdb_df["resi"]))

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("prot", str(pdb_file))

    model = structure[model_index]

    atoms = []

    for chain in model:
        chain_count = 0
        matched_count = 0

        for residue in chain:
            if residue.id[0] != " ":
                continue

            resi = residue.id[1]
            chain_count += 1

            if (chain.id, resi) in valid_residues:
                matched_count += 1
                atoms.extend(list(residue.get_atoms()))

    if not atoms:
        print(f"⚠️ No valid atoms found for {pdb_name}, skipping.")
        return

    ns = NeighborSearch(atoms)

    rows = []

    for chain in model:
        for residue in chain:

            if residue.id[0] != " ":
                continue

            chain_id = chain.id
            resi = residue.id[1]

            if (chain_id, resi) not in valid_residues:
                continue

            resn = residue.get_resname()
            neighbor_set = set()

            for atom in residue:
                neighbors = ns.search(atom.coord, cutoff)

                for neighbor_atom in neighbors:
                    neighbor_res = neighbor_atom.get_parent()

                    if neighbor_res == residue:
                        continue

                    if neighbor_res.id[0] != " ":
                        continue

                    n_chain = neighbor_res.get_parent().id
                    n_resi = neighbor_res.id[1]

                    if n_chain != chain_id:
                        continue

                    if (n_chain, n_resi) not in valid_residues:
                        continue

                    neighbor_set.add(f"{n_resi}")

            rows.append({
                "target_id": pdb_name,
                "chain": chain_id,
                "resi": resi,
                "resn": resn,
                "neighbors": " ".join(sorted(neighbor_set, key=int)),
                "n_neighbors": len(neighbor_set),
            })

    neighbors_df = pd.DataFrame(rows)

    dataset_df = pd.read_csv(out_csv)

    if "neighbors" not in dataset_df.columns:
        dataset_df["neighbors"] = ""

    if "n_neighbors" not in dataset_df.columns:
        dataset_df["n_neighbors"] = 0

    dataset_df = update_dataset(
        dataset_df,
        neighbors_df,
        ["neighbors", "n_neighbors"]
    )

    dataset_df.to_csv(out_csv, index=False)

    print(f"✅ Neighbor data saved to {out_csv}")

    return dataset_df