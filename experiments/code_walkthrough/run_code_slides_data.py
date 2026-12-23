"""Real numbers for the source-code slides: tensor shapes and parameter counts, per-epoch loss curves,
and an empirical leakage check. lung_helpers.py is not modified: the loss is recorded by wrapping the loss class
that fit() creates, and the held-out loss is computed afterwards from the model state, without gradients.

Run in the reference environment, from the repository root:
    bash experiments/reference_env/run_ref.sh experiments/code_walkthrough/run_code_slides_data.py
Output: experiments/results/ref/code_walkthrough/code_slides_data.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_HERE = Path(__file__).resolve()
CODE = _HERE.parents[2]
sys.path[:0] = [str(CODE), str(CODE / "experiments"), str(_HERE.parent)]

from sklearn.metrics import roc_auc_score                          # noqa: E402
from sklearn.model_selection import KFold                          # noqa: E402
import lung_helpers                                                # noqa: E402
from lung_helpers import get_training_data, set_global_seed        # noqa: E402
from common import benchmarks as B                                 # noqa: E402
from common.data_setup import load_all                             # noqa: E402
from nlp_verify.nlp_modality import add_nlp_modality               # noqa: E402
from allcombo.run_paper_combos import make_filter                  # noqa: E402
from pipeline import spec, fit                           # noqa: E402

OUT = CODE / "experiments" / "results" / "ref" / "code_walkthrough"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = [("noam", 21, 0.824324), ("dyam", 17, 0.798256)]

_orig_bce = torch.nn.BCEWithLogitsLoss
LOG = {"cb": None}


class LoggedBCE(_orig_bce):
    """Same loss; after each call, the callback records the training loss and the held-out loss."""
    def forward(self, input, target):
        loss = super().forward(input, target)
        if LOG["cb"] is not None:
            LOG["cb"](float(loss.detach()), self.pos_weight)
        return loss


def held_out_tensors(clf, Xv):
    T = []
    for i, X in enumerate(Xv):
        X = np.asarray(X, dtype=np.float64)
        T.append(torch.tensor(np.nan_to_num(X if i in clf.noscale else clf.l_scalers[i].transform(X))).float())
    return T


def run(model, cfg, paper, ctx):
    label, mods, ftype, params = spec(model, cfg)
    frames, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
    filters = make_filter(ftype, ctx)
    torch.nn.BCEWithLogitsLoss = LoggedBCE
    set_global_seed(42)
    y_all, s_all, curves, folds = [], [], [], []
    for k, (tr, te) in enumerate(KFold(n_splits=B.FOLDS, random_state=0, shuffle=True).split(labels.index)):
        trp, vap = labels.index[tr], labels.index[te]
        holder = {}
        rec = {"train_bce": [], "l2": [], "total": [], "heldout_bce": []}

        def cb(train_loss, pos_weight):
            clf = holder["clf"]
            if "Xv" not in holder:
                holder["Xv"] = held_out_tensors(clf, [f.loc[vap, c].values for f, c in zip(frames, holder["cols"])])
                holder["Mv"] = torch.tensor(mask.loc[vap].astype(int).values).float()
                holder["yv"] = torch.tensor(labels.loc[vap, "label"].values).float()
            with torch.no_grad():
                out = clf.dyam(holder["Xv"], holder["Mv"])[0]
                hv = float(_orig_bce(pos_weight=pos_weight)(out, holder["yv"]))
                l2 = float(clf.dyam.get_l2_weight_sum())
            rec["train_bce"].append(train_loss); rec["l2"].append(l2)
            rec["total"].append(train_loss + params["alpha"] * l2); rec["heldout_bce"].append(hv)

        # same steps as pipeline.fit, with the classifier exposed to the callback
        mlist = [df.copy(deep=True) for df in frames]
        for pos, filt in filters.items():
            lung_helpers.l1_filter_features_list(mlist, filt["l1_selection_df"], labels, vap, pos, **filt["kwargs"])
        cols = [list(df.columns) for df in mlist]
        holder["cols"] = cols
        Cls = lung_helpers.MultiModalDynamicModelOvO if model in ("noam", "dyam_ovo") else lung_helpers.MultiModalDynamicModel
        clf = Cls(**params); holder["clf"] = clf
        LOG["cb"] = cb
        clf.fit([df.loc[trp].values for df in mlist], mask.loc[trp].astype(int).values, labels.loc[trp, "label"])
        LOG["cb"] = None
        s = clf.predict_proba([f.loc[vap, c].values for f, c in zip(frames, cols)], mask.loc[vap].astype(int).values)
        s_all += list(np.asarray(s).ravel()); y_all += list(labels.loc[vap, "label"].values)
        curves.append(rec)
        folds.append({"fold": k, "n_train": len(trp), "n_test": len(vap), "n_batches": int(np.ceil(len(trp) / 256)),
                      "n_features": [len(c) for c in cols], "n_updates": len(rec["train_bce"])})
    torch.nn.BCEWithLogitsLoss = _orig_bce
    auc = float(roc_auc_score(np.asarray(y_all, float), np.asarray(s_all, float)))
    print(f"{model} cfg{cfg}: instrumented out-of-fold AUC {auc:.6f} (paper {paper:.6f}) "
          f"{'OK' if abs(auc - paper) < 1e-5 else 'MISMATCH'}", flush=True)

    # shapes and parameters of the final model: the same pipeline fitted once on all patients
    set_global_seed(42)
    final, final_cols = fit(model, frames, mask, labels, filters, params, labels.index, labels.index[:0])
    dy = final.dyam
    shapes = {n: list(p.shape) for n, p in dy.named_parameters()}
    n_par = int(sum(p.numel() for p in dy.parameters()))
    return {"config_label": label, "modalities": mods, "params": {k: v for k, v in params.items()},
            "cv_auc_instrumented": auc, "paper_auc": paper, "curves": curves, "folds": folds,
            "final_input_dims": [len(c) for c in final_cols], "param_shapes": shapes, "n_parameters": n_par,
            "n_attn_linears": len(dy.l_attn_linears), "n_risk_linears": len(dy.l_risk_linears)}


def leakage_check(ctx):
    """For every fold of NOAM cfg 21: train/test overlap, and the pipeline rerun with the held-out labels flipped
    (selected features and held-out predictions must be identical if the held-out labels are never used)."""
    model, cfg = "noam", 21
    label, mods, ftype, params = spec(model, cfg)
    frames, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
    filters = make_filter(ftype, ctx)
    rows = []
    for k, (tr, te) in enumerate(KFold(n_splits=B.FOLDS, random_state=0, shuffle=True).split(labels.index)):
        trp, vap = labels.index[tr], labels.index[te]
        res = []
        for flip in (False, True):
            lab = labels.copy()
            if flip:
                lab.loc[vap, "label"] = 1 - lab.loc[vap, "label"]
            set_global_seed(42)
            clf, cols = fit(model, frames, mask, lab, filters, params, trp, vap)
            s = np.asarray(clf.predict_proba([f.loc[vap, c].values for f, c in zip(frames, cols)],
                                             mask.loc[vap].astype(int).values), float).ravel()
            res.append((cols, s))
        rows.append({"fold": k, "overlap": int(len(set(trp) & set(vap))), "n_train": len(trp), "n_test": len(vap),
                     "same_features": res[0][0] == res[1][0], "max_abs_score_diff": float(np.max(np.abs(res[0][1] - res[1][1])))})
        print(f"fold {k}: overlap {rows[-1]['overlap']}, same features {rows[-1]['same_features']}, "
              f"max |score diff| {rows[-1]['max_abs_score_diff']:.2e}", flush=True)
    covered = sorted(set().union(*[set(labels.index[te]) for _, te in KFold(B.FOLDS, random_state=0, shuffle=True).split(labels.index)]))
    return {"rows": rows, "each_patient_tested_once": len(covered) == len(labels), "n_patients": len(labels),
            "n_rows_per_patient_in_model_input": int(frames[0].index.duplicated().sum() == 0)}


def main():
    ctx = load_all()
    add_nlp_modality(ctx)
    out = {"env": "ref-linux-py38", "runs": {}}
    for model, cfg, paper in RUNS:
        out["runs"][f"{model}_cfg{cfg}"] = run(model, cfg, paper, ctx)
    out["leakage"] = leakage_check(ctx)
    (OUT / "code_slides_data.json").write_text(json.dumps(out), encoding="utf-8")
    print("DONE ->", OUT / "code_slides_data.json")


if __name__ == "__main__":
    main()
