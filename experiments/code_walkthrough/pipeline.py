"""Shared helpers of the code-walkthrough scripts: the model specification and one fit of the 10-fold loop.

spec(model, cfg) returns the configuration label, the input sources and the parameters used for the thesis
(B.MODEL_PARAMS: 125 epochs, lr 0.01, alpha 0.001, beta 0); fit(...) runs one fold exactly as the cross-validation
of the thesis: radiomics feature selection without the patients in exclude_px, then the model on train_px.
"""
from allcombo.run_paper_combos import PAPER_COMBOS
from common import benchmarks as B
from lung_helpers import MultiModalDynamicModel, MultiModalDynamicModelOvO, l1_filter_features_list

# (model, configuration number 1-21, thesis AUC of the main partition): best configuration of each model
MODELS = [("dyam", 17, 0.798256), ("dyam_ovo", 18, None), ("dyam_nlp", 21, None), ("noam", 21, 0.824324)]
OVO = {"dyam_ovo", "noam"}
NLP = {"dyam_nlp", "noam"}


def spec(model, cfg):
    label, mods, ftype = PAPER_COMBOS[cfg - 1]
    if model in NLP:
        mods = [m for m in mods if m != "cnl_dem_labs"] + ["cnl_nlp"]
    params = dict(B.MODEL_PARAMS)
    params["no_scale"] = [mods.index("cnl_nlp")] if "cnl_nlp" in mods else []
    if len(mods) == 1:
        params["attention_gate_enabled"] = False
    if model in OVO:
        params = {k: v for k, v in params.items() if k != "cross_modality_enabled"}
    return label, mods, ftype, params


def fit(model, frames, mask, labels, filters, params, train_px, exclude_px):
    """One fit, as in the cross-validation loop: feature selection without exclude_px, then the model on train_px."""
    mlist = [df.copy(deep=True) for df in frames]
    for pos, filt in filters.items():
        l1_filter_features_list(mlist, filt["l1_selection_df"], labels, exclude_px, pos, **filt["kwargs"])
    if any(len(df.columns) == 0 for df in mlist):
        return None, None
    clf = (MultiModalDynamicModelOvO if model in OVO else MultiModalDynamicModel)(**params)
    clf.fit([df.loc[train_px].values for df in mlist], mask.loc[train_px].astype(int).values, labels.loc[train_px, "label"])
    return clf, [list(df.columns) for df in mlist]
