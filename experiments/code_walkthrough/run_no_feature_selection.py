"""Ablation: radiomics feature selection removed (all radiomics columns go into the model) vs the paper pipeline.

Same 10-fold CV, seed, params and configurations as the thesis (best configuration of each model);
the only change is filters = {} (no outlier / robustness / elastic-net selection). Other sources were never filtered.
Reports out-of-fold AUC (+DeLong CI), mean training-fold AUC (overfitting), input dims and parameter count.

Run in the reference environment, from the repository root:
    bash experiments/reference_env/run_ref.sh experiments/code_walkthrough/run_no_feature_selection.py
Output: experiments/results/ref/code_walkthrough/no_feature_selection.json
"""
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
CODE = _HERE.parents[2]
sys.path[:0] = [str(CODE), str(CODE / "experiments"), str(_HERE.parent)]

from sklearn.metrics import roc_auc_score                          # noqa: E402
from sklearn.model_selection import KFold                          # noqa: E402
from lung_helpers import get_training_data, set_global_seed, auc_roc_ci  # noqa: E402
from common import benchmarks as B                                 # noqa: E402
from common.data_setup import load_all                             # noqa: E402
from nlp_verify.nlp_modality import add_nlp_modality               # noqa: E402
from allcombo.run_paper_combos import make_filter                  # noqa: E402
from pipeline import MODELS, spec, fit                   # noqa: E402

OUT = CODE / "experiments" / "results" / "ref" / "code_walkthrough"
OUT.mkdir(parents=True, exist_ok=True)


def run(model, cfg, frames, mask, labels, filters, params):
    set_global_seed(42)
    y, s, tr_auc, dims, npar = [], [], [], [], []
    for tr, te in KFold(n_splits=B.FOLDS, random_state=0, shuffle=True).split(labels.index):
        trp, vap = labels.index[tr], labels.index[te]
        clf, cols = fit(model, frames, mask, labels, filters, params, trp, vap)
        s += list(np.asarray(clf.predict_proba([f.loc[vap, c].values for f, c in zip(frames, cols)],
                                               mask.loc[vap].astype(int).values), float).ravel())
        y += list(labels.loc[vap, "label"].values)
        st = np.asarray(clf.predict_proba([f.loc[trp, c].values for f, c in zip(frames, cols)],
                                          mask.loc[trp].astype(int).values), float).ravel()
        tr_auc.append(float(roc_auc_score(labels.loc[trp, "label"].values, st)))
        dims.append([len(c) for c in cols])
        npar.append(int(sum(p.numel() for p in clf.dyam.parameters())))
    y, s = np.asarray(y, float), np.asarray(s, float)
    auc, ci = auc_roc_ci(y, s, 0.95)
    return {"auc": float(auc), "ci": [float(ci[0]), float(ci[1])], "train_auc_mean": float(np.mean(tr_auc)),
            "train_auc_sd": float(np.std(tr_auc)), "dims_fold0": dims[0], "dims_min": np.min(dims, 0).tolist(),
            "dims_max": np.max(dims, 0).tolist(), "n_params_min": min(npar), "n_params_max": max(npar)}


def main():
    ctx = load_all()
    add_nlp_modality(ctx)
    out = {"env": "ref-linux-py38", "runs": {}}
    for model, cfg, _ in MODELS:
        label, mods, ftype, params = spec(model, cfg)
        frames, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
        res = {"config_label": label, "modalities": mods, "n_patients": len(labels)}
        for tag, filt in (("selection", make_filter(ftype, ctx)), ("no_selection", {})):
            r = run(model, cfg, frames, mask, labels, filt, params)
            res[tag] = r
            print(f"{model} cfg{cfg} {tag}: AUC {r['auc']:.6f} CI {r['ci'][0]:.3f}-{r['ci'][1]:.3f} "
                  f"train AUC {r['train_auc_mean']:.3f} dims {r['dims_fold0']} params {r['n_params_min']}-{r['n_params_max']}",
                  flush=True)
        out["runs"][f"{model}_cfg{cfg}"] = res
    (OUT / "no_feature_selection.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("DONE ->", OUT / "no_feature_selection.json")


if __name__ == "__main__":
    main()
