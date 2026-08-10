import pandas as pd
import numpy as np
from pathlib import Path
from Bio.PDB import PDBParser


def run_patch_def(
    score_csv,
    pdb_dir,
    output_csv,
    patch_type,
    patch_size,
    n_patches,
):
    """
    Find top-scoring residue patches for each target.

    Parameters
    ----------
    score_csv : str or Path
        CSV with columns:
        target_id, resi, residue_score

    pdb_dir : str or Path
        Directory containing PDB files named:
        <target_id>.pdb

    output_csv : str or Path
        Output CSV.

    patch_type : str
        "angstrom"   -> include all residues within patch_size Å
        "n_residues" -> include patch_size nearest residues

    patch_size : float or int
        Distance cutoff in Å or number of residues.

    n_patches : int
        Number of top patches to keep per target.
    """

    # Ensure paths work whether provided as strings or Path objects
    score_csv = Path(score_csv)
    pdb_dir = Path(pdb_dir)
    output_csv = Path(output_csv)

    # ---------------------------------------------------------
    # Load residue scores
    # ---------------------------------------------------------
    df_scores = pd.read_csv(score_csv)

    required_cols = {"target_id", "resi", "residue_score"}
    missing = required_cols - set(df_scores.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    results = []

    # ---------------------------------------------------------
    # Process each target separately
    # ---------------------------------------------------------
    for target_id, df_target in df_scores.groupby("target_id"):

        pdb_file = pdb_dir / f"{target_id}.pdb"

        if not pdb_file.exists():
            print(f"WARNING: PDB not found for {target_id}")
            continue

        print(f"Processing {target_id}")

        # -----------------------------------------------------
        # Load structure
        # -----------------------------------------------------
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(target_id, str(pdb_file))

        # -----------------------------------------------------
        # Extract CA coordinates
        # -----------------------------------------------------
        residue_coords = {}

        for model in structure:
            for chain in model:
                for residue in chain:

                    if "CA" not in residue:
                        continue

                    resi = residue.id[1]
                    residue_coords[resi] = residue["CA"].get_coord()

            break  # first model only

        # -----------------------------------------------------
        # Keep only residues present in both files
        # -----------------------------------------------------
        df_target = df_target[
            df_target["resi"].isin(residue_coords.keys())
        ].copy()

        if df_target.empty:
            print(f"WARNING: No matching residues found for {target_id}")
            continue

        score_dict = dict(
            zip(
                df_target["resi"],
                df_target["residue_score"]
            )
        )

        residue_ids = list(score_dict.keys())

        # -----------------------------------------------------
        # Build patch centered on every residue
        # -----------------------------------------------------
        candidate_patches = []

        for center_resi in residue_ids:

            center_coord = residue_coords[center_resi]

            distances = []

            for other_resi in residue_ids:

                coord = residue_coords[other_resi]

                dist = np.linalg.norm(
                    center_coord - coord
                )

                distances.append(
                    (other_resi, dist)
                )

            # ---------------------------------------------
            # Patch definition
            # ---------------------------------------------
            if patch_type == "angstrom":

                patch_residues = [
                    resi
                    for resi, distance in distances
                    if distance <= patch_size
                ]

            elif patch_type == "n_residues":

                patch_residues = [
                    resi
                    for resi, distance in sorted(
                        distances,
                        key=lambda item: item[1]
                    )[:int(patch_size)]
                ]

            else:
                raise ValueError(
                    "patch_type must be "
                    "'angstrom' or 'n_residues'"
                )

            if not patch_residues:
                continue

            # ---------------------------------------------
            # Score patch
            # ---------------------------------------------
            patch_score = np.mean(
                [
                    score_dict[resi]
                    for resi in patch_residues
                ]
            )

            # ---------------------------------------------
            # Find the top three hotspot residues
            # ---------------------------------------------
            hotspots = sorted(
                patch_residues,
                key=lambda resi: score_dict[resi],
                reverse=True
            )[:3]

            candidate_patches.append(
                {
                    "center_resi": center_resi,
                    "patch_score": patch_score,
                    "patch_residues": sorted(patch_residues),
                    "hotspots": hotspots,
                }
            )

        # -----------------------------------------------------
        # Rank patches
        # -----------------------------------------------------
        candidate_patches.sort(
            key=lambda patch: patch["patch_score"],
            reverse=True
        )

        # -----------------------------------------------------
        # Remove duplicate patches
        # -----------------------------------------------------
        unique_patches = []
        seen = set()

        for patch in candidate_patches:

            patch_key = tuple(
                patch["patch_residues"]
            )

            if patch_key in seen:
                continue

            seen.add(patch_key)
            unique_patches.append(patch)

            if len(unique_patches) >= n_patches:
                break

        # -----------------------------------------------------
        # Store results
        # -----------------------------------------------------
        for patch_num, patch in enumerate(
            unique_patches,
            start=1
        ):

            results.append(
                {
                    "target_id": target_id,
                    "patch_num": patch_num,
                    "patch_score": patch["patch_score"],
                    "center_resi": patch["center_resi"],
                    "patch_residues": " ".join(
                        map(str, patch["patch_residues"])
                    ),
                    "hotspots": " ".join(
                        map(str, patch["hotspots"])
                    ),
                }
            )

    # ---------------------------------------------------------
    # Save output
    # ---------------------------------------------------------
    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df_out = pd.DataFrame(
        results,
        columns=[
            "target_id",
            "patch_num",
            "patch_score",
            "center_resi",
            "patch_residues",
            "hotspots",
        ]
    )

    df_out.to_csv(
        output_csv,
        index=False
    )

    print(
        f"Saved {len(df_out)} patches to "
        f"{output_csv}"
    )