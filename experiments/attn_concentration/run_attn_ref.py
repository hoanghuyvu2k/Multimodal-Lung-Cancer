"""Concentration of the attention weights: DyAM (cooperative) vs DyAM-OvO, 21 configurations (2026-12-19). Runs in ref-linux-py38.
One partition (seed 42, natural order, KFold(10, shuffle, rs=0)), standard configuration B.MODEL_PARAMS, filters as in run_paper_combos.
For each patient (out-of-fold): weights a_i over the available sources -> max a_i, normalised entropy H/log(n), max a_i * n (times the equal split).
Check: the AUC must equal the number in the paper (e.g. configuration 17 DyAM 0.798256)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(CODE / "experiments")]
from common import benchmarks as B
from common.data_setup import load_all
from lung_helpers import (MultiModalDynamicModel, MultiModalDynamicModelOvO, get_training_data,
                          l1_filter_features_list, set_global_seed)
from allcombo.run_paper_combos import PAPER_COMBOS, make_filter

OUT = CODE / "experiments" / "results" / "attn_concentration"; OUT.mkdir(parents=True, exist_ok=True)

def run(cls, mods_in, mask, outcomes, l1, params, seed=42, folds=10):
    set_global_seed(seed)
    p = dict(params)
    if cls is MultiModalDynamicModelOvO:
        p.pop("cross_modality_enabled", None)
    rows = {}
    kf = KFold(n_splits=folds, random_state=0, shuffle=True)
    for fold, (tr, te) in enumerate(kf.split(outcomes.index)):
        mlist = [df.copy(deep=True) for df in mods_in]
        trp, vap = outcomes.index[tr], outcomes.index[te]
        for pos, filt in l1.items():
            l1_filter_features_list(mlist, filt["l1_selection_df"], outcomes, vap, pos, **filt["kwargs"])
        if any(len(df.columns) == 0 for df in mlist):
            continue
        clf = cls(**p)
        clf.fit([df.loc[trp].values for df in mlist], mask.loc[trp].astype(int).values, outcomes.loc[trp, "label"])
        Xv, Mv = [df.loc[vap].values for df in mlist], mask.loc[vap].astype(int).values
        score = np.asarray(clf.predict_proba(Xv, Mv)).ravel()
        mix = np.asarray(clf.get_summary_scores(Xv, Mv)[2])
        att = mix.sum(axis=2) if mix.ndim == 3 else mix          # OvO: outer product a a^T -> row sums = a_i
        m = mask.loc[vap].astype(int).values
        for i, px in enumerate(vap):
            rows[px] = {"label": float(outcomes.loc[px, "label"]), "score": float(score[i]),
                        "att": [float(v) for v in att[i]], "mask": [int(v) for v in m[i]]}
    return rows

def conc(rows):
    mx, ent, ratio = [], [], []
    for r in rows.values():
        a = np.array(r["att"])[np.array(r["mask"]) == 1]
        n = len(a)
        if n < 2:
            continue
        a = a / a.sum()
        mx.append(a.max()); ratio.append(a.max() * n)
        ent.append(float(-(a[a > 0] * np.log(a[a > 0])).sum() / np.log(n)))
    return {"max_mean": float(np.mean(mx)), "ratio_mean": float(np.mean(ratio)), "ent_mean": float(np.mean(ent)),
            "share_max_gt_half": float(np.mean(np.array(mx) > 0.5)), "n_pat": len(mx)}

ctx = load_all()
res = {}
for k, (lab, mods, ftype) in enumerate(PAPER_COMBOS, 1):
    if len(mods) < 2:
        continue
    data, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
    params = dict(B.MODEL_PARAMS)
    for name, cls in (("dyam", MultiModalDynamicModel), ("ovo", MultiModalDynamicModelOvO)):
        rows = run(cls, data, mask, labels, make_filter(ftype, ctx), params)
        y = np.array([r["label"] for r in rows.values()]); s = np.array([r["score"] for r in rows.values()])
        c = conc(rows); c["auc"] = float(roc_auc_score(y, s)); c["n_sources"] = len(mods)
        res[f"{k}|{lab}|{name}"] = c
        json.dump({key: rows for key in [f"{k}|{lab}|{name}"]}, open(OUT / f"rows_{k}_{name}.json", "w"))
        print(f"RES {k:2d} {lab:40s} {name:4s} AUC {c['auc']:.4f}  max_a {c['max_mean']:.3f}  x_equal {c['ratio_mean']:.2f}  "
              f"Hnorm {c['ent_mean']:.3f}  P(max>0.5) {c['share_max_gt_half']:.2f}", flush=True)
        json.dump(res, open(OUT / "results.json", "w"), indent=1)
print("DONE")
