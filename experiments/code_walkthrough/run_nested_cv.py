"""Nested cross-validation: how the hyper-parameters would be tuned without leakage (NOAM cfg 21).

Outer loop: the 10 folds of the paper (KFold(10, shuffle, random_state=0)). For each outer fold, only its
222-223 training patients are used to choose (lr, alpha): inner KFold(5, shuffle, random_state=0); for every
grid point the full pipeline (radiomics feature selection without the inner-validation AND outer-test patients,
then the model) is fitted on the inner-training patients and scored on the inner-validation patients; the inner
AUC is computed on the pooled inner out-of-fold scores. The grid point with the highest inner AUC (ties: the
paper value first) is refitted on all outer-training patients (selection without the outer-test patients) and
scores the outer-test patients. The outer-test patients never take part in any choice.
Feature selection does not depend on (lr, alpha), so it is computed once per inner fold and reused for the grid.
set_global_seed(42) before every model fit (so the run is reproducible; the paper sets it once per CV run, so the
fixed-parameter number of this script is not bit-identical to 0.824324 and is reported separately).

Run in the reference environment, from the repository root:
    bash experiments/reference_env/run_ref.sh experiments/code_walkthrough/run_nested_cv.py
Output: experiments/results/ref/code_walkthrough/nested_cv.json
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
CODE = _HERE.parents[2]
sys.path[:0] = [str(CODE), str(CODE / "experiments"), str(_HERE.parent)]

from sklearn.metrics import roc_auc_score                          # noqa: E402
from sklearn.model_selection import KFold                          # noqa: E402
from lung_helpers import (MultiModalDynamicModelOvO, get_training_data,  # noqa: E402
                          l1_filter_features_list, set_global_seed, auc_roc_ci)
from common import benchmarks as B                                 # noqa: E402
from common.data_setup import load_all                             # noqa: E402
from nlp_verify.nlp_modality import add_nlp_modality               # noqa: E402
from allcombo.run_paper_combos import make_filter                  # noqa: E402
from pipeline import spec                                # noqa: E402

OUT = CODE / "experiments" / "results" / "ref" / "code_walkthrough"
OUT.mkdir(parents=True, exist_ok=True)
LRS = [0.01, 0.001, 0.1]          # paper value first (wins ties)
ALPHAS = [0.001, 0.0001, 0.01]
GRID = list(itertools.product(LRS, ALPHAS))
INNER = 5


def select(frames, labels, filters, exclude):
    """Radiomics feature selection without the patients in `exclude` (as l1_filter_features_list in train_ovo)."""
    mlist = [df.copy(deep=True) for df in frames]
    for pos, filt in filters.items():
        l1_filter_features_list(mlist, filt["l1_selection_df"], labels, exclude, pos, **filt["kwargs"])
    return mlist


def fit_score(mlist, mask, labels, params, train_px, test_px):
    if any(len(df.columns) == 0 for df in mlist):
        return np.zeros(len(test_px))
    set_global_seed(42)
    clf = MultiModalDynamicModelOvO(**params)
    clf.fit([df.loc[train_px].values for df in mlist], mask.loc[train_px].astype(int).values,
            labels.loc[train_px, "label"])
    return np.asarray(clf.predict_proba([df.loc[test_px].values for df in mlist],
                                        mask.loc[test_px].astype(int).values), float).ravel()


def main():
    t0 = time.time()
    ctx = load_all()
    add_nlp_modality(ctx)
    label, mods, ftype, params = spec("noam", 21)
    frames, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
    filters = make_filter(ftype, ctx)
    out = {"env": "ref-linux-py38", "model": "noam", "cfg": 21, "config_label": label, "grid_lr": LRS,
           "grid_alpha": ALPHAS, "epochs": params["epochs"], "inner_folds": INNER, "outer": []}
    y_all, s_nested, s_fixed = [], [], []
    for k, (tr, te) in enumerate(KFold(n_splits=B.FOLDS, random_state=0, shuffle=True).split(labels.index)):
        otr, ote = labels.index[tr], labels.index[te]
        inner_scores = {g: np.zeros(len(otr)) for g in GRID}
        pos = {p: i for i, p in enumerate(otr)}
        for itr, ite in KFold(n_splits=INNER, random_state=0, shuffle=True).split(otr):
            i_tr, i_va = otr[itr], otr[ite]
            mlist = select(frames, labels, filters, i_va.append(ote))     # never sees inner-val or outer-test
            for g in GRID:
                p = dict(params, lr=g[0], alpha=g[1])
                inner_scores[g][[pos[x] for x in i_va]] = fit_score(mlist, mask, labels, p, i_tr, i_va)
        y_in = labels.loc[otr, "label"].values
        inner_auc = {g: float(roc_auc_score(y_in, inner_scores[g])) for g in GRID}
        best = max(GRID, key=lambda g: (round(inner_auc[g], 10), -GRID.index(g)))
        mlist = select(frames, labels, filters, ote)
        sn = fit_score(mlist, mask, labels, dict(params, lr=best[0], alpha=best[1]), otr, ote)
        sf = fit_score(mlist, mask, labels, params, otr, ote)
        y_all += list(labels.loc[ote, "label"].values); s_nested += list(sn); s_fixed += list(sf)
        out["outer"].append({"fold": k, "best_lr": best[0], "best_alpha": best[1],
                             "inner_auc": {f"lr={g[0]},alpha={g[1]}": inner_auc[g] for g in GRID}})
        print(f"outer {k}: best lr={best[0]} alpha={best[1]} inner AUC {inner_auc[best]:.3f} "
              f"(paper params {inner_auc[GRID[0]]:.3f})  [{time.time() - t0:.0f}s]", flush=True)
        (OUT / "nested_cv.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    y = np.asarray(y_all, float)
    for tag, s in (("nested", s_nested), ("fixed_paper_params", s_fixed)):
        auc, ci = auc_roc_ci(y, np.asarray(s, float), 0.95)
        out[f"auc_{tag}"] = float(auc); out[f"ci_{tag}"] = [float(ci[0]), float(ci[1])]
        print(f"{tag}: outer AUC {auc:.6f} CI {ci[0]:.3f}-{ci[1]:.3f}", flush=True)
    out["minutes"] = (time.time() - t0) / 60
    (OUT / "nested_cv.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("DONE ->", OUT / "nested_cv.json")


if __name__ == "__main__":
    main()
