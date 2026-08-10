import os
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch


def run_interface(
    pdb_file,
    data_csv,
    out_csv,
    cutoff,
):
    """
    Identify residues in target chains
    that are in contact with the binder chains using a distance cutoff.

    The target chain is read from data_csv using:
        binder_id == pdb_file.stem (Complex PDB)
        target_chain = chain1
    """

    # Get target chain from CSV
    df_data = pd.read_csv(data_csv)

    pdb_name = pdb_file.stem

    match = df_data[df_data["binder_id"] == pdb_name]

    if match.empty:
        raise ValueError(f"No matching binder_id found for {pdb_name} in {data_csv}")

    target_chain = match.iloc[0]["chain1"]

    # Parse structure
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("prot", str(pdb_file))
    model = structure[0]

    atoms = list(model.get_atoms())
    ns = NeighborSearch(atoms)

    rows = []

    # Counter for renumbering residues per binder_id
    res_counter = 0

    # Find interface residues

    for chain in model:

        # Only analyze the target chain
        if chain.id != target_chain:
            continue

        for res in chain:

            # Skip heteroatoms/water
            if res.id[0] != " ":
                continue

            is_interface = 0

            for atom in res:
                neighbors = ns.search(atom.coord, cutoff)

                for n in neighbors:
                    parent_res = n.get_parent()
                    parent_chain = parent_res.get_parent()

                    # Skip atoms from the same residue
                    if parent_res == res:
                        continue

                    # Interface if touching any other chain
                    if parent_chain.id != target_chain:
                        is_interface = 1
                        break

                if is_interface:
                    break

            # Renumber residues sequentially
            res_counter += 1

            rows.append({
                "binder_id": pdb_name,
                "chain": chain.id,
                "resi": res_counter,
                "resn": res.get_resname(),
                "is_interface": is_interface
            })

    df = pd.DataFrame(rows)

    write_header = not os.path.exists(out_csv)
    df.to_csv(out_csv, mode="a", header=write_header, index=False)

    print(f"✅ Interface residues using binder chain {target_chain} saved to {out_csv}")

    return df