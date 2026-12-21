"""
4 fixed benchmark configs, used for every method so that the results are comparable.

The old AUC references (1 seed, from an internal OvO note) are for qualitative comparison only;
they are NOT a baseline. The real baseline was locked in Step 3 with 5 seeds.
"""

RAD = ["rad_lesion_pc", "rad_lesion_pl", "rad_lesion_ln"]

MODEL_PARAMS = {
    "epochs": 125,
    "lr": 0.01,
    "alpha": 0.001,
    "beta": 0.0,
    "cross_modality_enabled": False,
}

SEEDS = [42, 7, 123, 2024, 31337]
FOLDS = 10

BENCHMARKS = {
    "BM1": {
        "name": "Rad+IHC-G+Gen+PDL1",
        "modalities": RAD + ["path_ihc_glcm", "gen_driver_mut_amp", "cnl_pdl1_score"],
        "use_rad_filters": True,
        "ref_auc_original": 0.7839,
        "ref_auc_ovo": 0.8003,
    },
    "BM2": {
        "name": "Rad+IHC-G+Gen+PDL1+Labs",
        "modalities": RAD + ["path_ihc_glcm", "gen_driver_mut_amp",
                             "cnl_pdl1_score", "cnl_dem_labs"],
        "use_rad_filters": True,
        "ref_auc_original": 0.7879,
        "ref_auc_ovo": 0.7834,
    },
    "BM3": {
        "name": "Rad+Gen",
        "modalities": RAD + ["gen_driver_mut_amp"],
        "use_rad_filters": True,
        "ref_auc_original": 0.7384,
        "ref_auc_ovo": 0.7548,
    },
    "BM4": {
        "name": "PDL1+Gen",
        "modalities": ["cnl_pdl1_score", "gen_driver_mut_amp"],
        "use_rad_filters": False,
        "ref_auc_original": 0.6931,
        "ref_auc_ovo": 0.7157,
    },
}

# Standard config used for diagnostics and for the paired bootstrap that decides keep/delete
PRIMARY = "BM1"


def get_filters(bm_key, ctx):
    """Return the l1_dfs_filter that fits the benchmark."""
    return ctx.rad_filters if BENCHMARKS[bm_key]["use_rad_filters"] else {}
