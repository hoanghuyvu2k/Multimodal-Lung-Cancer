"""Example outputs for the code-walkthrough slides, blocks 7 (response prediction) and 8 (survival), from the saved
out-of-fold scores of NOAM, configuration 21 (experiments/results/ref/single21/scores/21__ovo_nlp.csv). No training.
  * block 7: class = 1{s > 0} (s > 0: no response), confusion matrix, sensitivity, specificity, AUC
  * block 8: median split of s -> Kaplan-Meier medians, log-rank; Cox (score min-max scaled, 5 covariates, penalizer 0.1);
             tdAUC is read from tdauc_21.json (scikit-survival is not installed in ref-linux-py38)
Run in the reference environment, from the repository root:
    bash experiments/reference_env/run_ref.sh experiments/code_walkthrough/response_survival_examples.py
Output: experiments/results/ref/code_walkthrough/response_survival_examples.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.metrics import roc_auc_score

CODE = Path(__file__).resolve().parents[2]
SC = CODE / "experiments" / "results" / "ref" / "single21"
CLIN = CODE / "datasets" / "18193MSKMINDProjectM-OmnibusInventory_DATA_2021-12-20_1540-WITH-TB-and-SCANNER.csv"
COVS = ["age", "ecog", "albumin", "dnlr", "liver_mets"]
EX = ["P-0004476", "P-0029148", "P-0033239", "P-0003635"]

sc = pd.read_csv(SC / "scores" / "21__ovo_nlp.csv", index_col=0)
clin = pd.read_csv(CLIN).drop_duplicates("dmp_pt_id").set_index("dmp_pt_id")
c = clin.reindex(sc.index)
y, s = sc["label"].astype(int), sc["score"]
pred = (s > 0).astype(int)
out = {"source": "experiments/results/ref/single21/scores/21__ovo_nlp.csv", "n": int(len(sc)),
       "auc": float(roc_auc_score(y, s)),
       "confusion": {"tn": int(((pred == 0) & (y == 0)).sum()), "fp": int(((pred == 1) & (y == 0)).sum()),
                     "fn": int(((pred == 0) & (y == 1)).sum()), "tp": int(((pred == 1) & (y == 1)).sum())}}
cm = out["confusion"]
out["sensitivity"] = cm["tp"] / (cm["tp"] + cm["fn"])
out["specificity"] = cm["tn"] / (cm["tn"] + cm["fp"])
out["accuracy"] = (cm["tp"] + cm["tn"]) / len(sc)

t, e = c["pfs"].astype(float).values, c["pfs_censor"].astype(int).values
med = float(s.median())
hi = (s > med).values
out["pfs"] = {"events": int(e.sum()), "median_time_obs": float(np.median(t)), "min": float(t.min()), "max": float(t.max())}
out["km"] = {"score_median": med}
for name, m in (("low", ~hi), ("high", hi)):
    k = KaplanMeierFitter().fit(t[m], e[m])
    out["km"][name] = {"n": int(m.sum()), "events": int(e[m].sum()), "median_pfs": float(k.median_survival_time_),
                       "S6": float(k.predict(6)), "S12": float(k.predict(12))}
lr = logrank_test(t[hi], t[~hi], event_observed_A=e[hi], event_observed_B=e[~hi])
out["km"]["chi2"], out["km"]["p"] = float(lr.test_statistic), float(lr.p_value)

d = sc[["score"]].join(c[COVS + ["pfs", "pfs_censor"]], how="inner").dropna()
d["score"] = (d["score"] - d["score"].min()) / (d["score"].max() - d["score"].min())
cph = CoxPHFitter(penalizer=0.1).fit(d, duration_col="pfs", event_col="pfs_censor")
out["cox"] = {"n": int(len(d)), "rows": {k: {"hr": float(r["exp(coef)"]), "lo": float(r["exp(coef) lower 95%"]),
                                             "hi": float(r["exp(coef) upper 95%"]), "p": float(r["p"])}
                                         for k, r in cph.summary.iterrows()}}
out["tdauc"] = json.loads((SC / "tdauc_21.json").read_text())["21__ovo_nlp"]
out["examples"] = {p: {"label": int(y[p]), "s": float(s[p]), "pred": int(pred[p]), "group": "high" if s[p] > med else "low",
                       "pfs": float(c.loc[p, "pfs"]), "pfs_censor": int(c.loc[p, "pfs_censor"]),
                       "score_scaled": float(d.loc[p, "score"])} for p in EX}
dst = CODE / "experiments" / "results" / "ref" / "code_walkthrough" / "response_survival_examples.json"
dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
