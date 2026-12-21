"""p-values and 95% CIs for the single-partition survival metrics of the 21 configurations (paper_1seed Table 9/10).
NO training: reads the saved out-of-fold scores experiments/results/ref/single21/scores/<idx>__<model>.csv (ref-linux-py38 run of
run_survival_21combos_single.py) and refits the same models:
  * Cox HR of the risk score: lung_helpers.compute_multivariate_cox (score min-max scaled to [0,1], covariates age/ecog/albumin/dnlr/liver_mets,
    penalizer 0.1 = the fit behind the existing table HR). Reports HR, 95% CI and p from that fit.
    Sensitivity: the same model unpenalised (penalizer 0).
  * Log-rank at the median risk score: chi2 (as in the table) and its p (1 d.f.).
Run:  run_ref.sh experiments/survival/surv_pvalues_single21.py     Out: experiments/results/ref/single21/surv_pvalues.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from lung_helpers import compute_multivariate_cox                                  # noqa: E402
from nlp_verify import verify_nlp_5seed as V                                       # noqa: E402
from allcombo.run_paper_combos import PAPER_COMBOS                                 # noqa: E402

SC = ROOT / "experiments" / "results" / "ref" / "single21" / "scores"
OUT = ROOT / "experiments" / "results" / "ref" / "single21" / "surv_pvalues.json"
COVS = ["age", "ecog", "albumin", "dnlr", "liver_mets"]


def cox_row(cph):
    s = cph.summary.loc["score"]
    return dict(hr=float(s["exp(coef)"]), lo=float(s["exp(coef) lower 95%"]), hi=float(s["exp(coef) upper 95%"]), p=float(s["p"]))


def unpenalised(s, clin):
    d = s[["score"]].join(clin[COVS + ["pfs", "pfs_censor"]], how="inner").dropna()
    r = d["score"].max() - d["score"].min()
    d["score"] = (d["score"] - d["score"].min()) / r
    return cox_row(CoxPHFitter(penalizer=0.0).fit(d, "pfs", "pfs_censor"))


def main():
    clin = V.load_clinical()
    res = {}
    for k, (label, mods, ftype) in enumerate(PAPER_COMBOS, 1):
        for m in ("dyam", "ovo", "dyam_nlp", "ovo_nlp"):
            f = SC / f"{k:02d}__{m}.csv"
            if not f.exists():
                continue
            s = pd.read_csv(f, index_col=0)
            c = clin.loc[s.index]
            hi = (s["score"] > s["score"].median()).values
            lr = logrank_test(c.loc[hi, "pfs"], c.loc[~hi, "pfs"], event_observed_A=c.loc[hi, "pfs_censor"],
                              event_observed_B=c.loc[~hi, "pfs_censor"])
            e = {"n": int(len(s)), "events": int(c["pfs_censor"].sum()), "km_chi2": float(lr.test_statistic), "km_p": float(lr.p_value)}
            e.update({"cox_" + a: b for a, b in cox_row(compute_multivariate_cox(s, clin)).items()})
            e.update({"cox0_" + a: b for a, b in unpenalised(s, clin).items()})
            res[f"{k:02d}__{m}"] = e
            print(f"{k:>2} {label:<26}{m:<9} HR {e['cox_hr']:.2f} ({e['cox_lo']:.2f}-{e['cox_hi']:.2f}) p {e['cox_p']:.2g} | "
                  f"unpen HR {e['cox0_hr']:.2f} p {e['cox0_p']:.2g} | KM {e['km_chi2']:.1f} p {e['km_p']:.2g}", flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("DONE", len(res))


if __name__ == "__main__":
    main()
