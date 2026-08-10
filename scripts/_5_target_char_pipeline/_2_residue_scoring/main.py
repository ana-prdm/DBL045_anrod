from ._01_residue_score import run_model

def run_residue_score(
        input_csv,
        output_csv,
        model_file,
        model_scaler,
        model_features,


):

    run_model(
        input_csv,
        output_csv,
        model_file,
        model_scaler,
        model_features,
        id_columns=("target_id", "chain", "resi")
        )



