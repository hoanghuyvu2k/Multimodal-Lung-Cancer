"""Leakage sanity check with random labels (as in the Ultralytics data-leakage page: noise must score about 0.5).

NOAM cfg 21, the exact paper pipeline (10-fold KFold rs 0, seed 42, feature selection inside each fold).
Labels are permuted over all 247 patients BEFORE the split (class counts and pos_weight unchanged);
the permuted labels go to feature selection and to training. Two arms per labelling:
  correct : feature selection without the held-out fold (the code of the paper)
  leaky   : feature selection on all 247 patients (exclude set empty), the error the page warns about
Also the real labels in both arms (correct must give 0.824324).
If selection removes every column of a source, fit() returns None: that fold's patients get a constant
score (0) and the event is counted.

Run in the reference environment, from the repository root:
    bash experiments/reference_env/run_ref.sh experiments/code_walkthrough/run_random_label_test.py
Output: experiments/results/ref/code_walkthrough/random_label_test.json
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
from lung_helpers import get_training_data, set_global_seed        # noqa: E402
from common import benchmarks as B                                 # noqa: E402
from common.data_setup import load_all                             # noqa: E402
from nlp_verify.nlp_modality import add_nlp_modality               # noqa: E402
from allcombo.run_paper_combos import make_filter                  # noqa: E402
from pipeline import spec, fit                           # noqa: E402

OUT = CODE / "experiments" / "results" / "ref" / "code_walkthrough"
OUT.mkdir(parents=True, exist_ok=True)
PERM_SEEDS = [0, 1, 2, 3, 4]


def run(model, frames, mask, labels, filters, params, leaky):
    set_global_seed(42)
    y, s, empty, tr_auc = [], [], 0, []
    for tr, te in KFold(n_splits=B.FOLDS, random_state=0, shuffle=True).split(labels.index):
        trp, vap = labels.index[tr], labels.index[te]
        clf, cols = fit(model, frames, mask, labels, filters, params, trp, vap[:0] if leaky else vap)
        y += list(labels.loc[vap, "label"].values)
        if clf is None:
            empty += 1
            s += [0.0] * len(vap)
            continue
        s += list(np.asarray(clf.predict_proba([f.loc[vap, c].values for f, c in zip(frames, cols)],
                                               mask.loc[vap].astype(int).values), float).ravel())
        st = np.asarray(clf.predict_proba([f.loc[trp, c].values for f, c in zip(frames, cols)],
                                          mask.loc[trp].astype(int).values), float).ravel()
        tr_auc.append(float(roc_auc_score(labels.loc[trp, "label"].values, st)))
    return {"auc": float(roc_auc_score(np.asarray(y, float), np.asarray(s, float))), "empty_folds": empty,
            "train_auc_mean": float(np.mean(tr_auc)) if tr_auc else None}


def main():
    ctx = load_all()
    add_nlp_modality(ctx)
    model, cfg = "noam", 21
    label, mods, ftype, params = spec(model, cfg)
    frames, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
    filters = make_filter(ftype, ctx)
    out = {"env": "ref-linux-py38", "model": model, "cfg": cfg, "config_label": label, "n": len(labels),
           "perm_seeds": PERM_SEEDS, "runs": []}
    for tag in ["real"] + [f"perm{k}" for k in PERM_SEEDS]:
        lab = labels.copy()
        if tag != "real":
            rng = np.random.default_rng(int(tag[4:]))
            lab["label"] = rng.permutation(lab["label"].values)
        for leaky in (False, True):
            r = run(model, frames, mask, lab, filters, params, leaky)
            r.update(labels=tag, arm="leaky" if leaky else "correct")
            out["runs"].append(r)
            print(f"{tag:6s} {r['arm']:7s} AUC {r['auc']:.6f} train {r['train_auc_mean']} empty {r['empty_folds']}",
                  flush=True)
            (OUT / "random_label_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for arm in ("correct", "leaky"):
        a = [r["auc"] for r in out["runs"] if r["arm"] == arm and r["labels"] != "real"]
        out[f"perm_{arm}_mean"], out[f"perm_{arm}_sd"] = float(np.mean(a)), float(np.std(a, ddof=1))
        print(f"random labels, {arm}: AUC {np.mean(a):.3f} +- {np.std(a, ddof=1):.3f}", flush=True)
    (OUT / "random_label_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("DONE ->", OUT / "random_label_test.json")


if __name__ == "__main__":
    main()
