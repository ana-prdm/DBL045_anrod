from ._1_train import train_residue_model

def run_model(
        input_csv,
        model_file,
        scaler_file,
        feature_file,
        results_csv,
        weights_csv,
        config
):

    train_residue_model(
        input_csv,
        model_file,
        scaler_file,
        feature_file,
        results_csv,
        weights_csv,
        K_outer=config["model"]["K_outer"],
        K_inner=config["model"]["K_inner"],
        use_groups=config["model"]["use_groups"],
    )

