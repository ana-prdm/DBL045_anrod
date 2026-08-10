import pandas as pd

def run_feature_weigh(out_csv): 

    # Load dataset
    df = pd.read_csv(out_csv)

    # Multiply selected properties by relative SASA
    properties = ["hydrophobicity", "hopp_woods", "charge", "hbonds"]

    for prop in properties:
        df[f"{prop}_rel_sasa"] = df[prop] * df["rel_sasa"]

    # Save updated dataframe
    df.to_csv(out_csv, index=False)

    print("Done! New columns added:")
    print([f"{prop}_rel_sasa" for prop in properties])
    print(f"Saved to {out_csv}")