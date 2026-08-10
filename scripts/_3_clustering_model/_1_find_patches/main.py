from ._01_patch_def import run_patch_def
from ._02_patch_data import run_patch_features

def run_patches(
    score_csv,
    pdb_dir,
    patch_csv,
    config,
    res_data_csv,
    patch_feature_csv


): 
    run_patch_def(
        score_csv,
        pdb_dir,
        patch_csv,
        patch_type=config["patches"]["patch_type"],      
        patch_size=config["patches"]["patch_size"],              
        n_patches=config["patches"]["n_patches"],
    )

    run_patch_features(
        res_data_csv,
        patch_csv,
        patch_feature_csv
    )
