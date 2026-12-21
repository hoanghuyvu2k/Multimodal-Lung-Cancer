"""Two comparisons of OvO+NLP vs DyAM over 5 seeds for paper_1seed (appendix, Note S5): pooled AUC difference, patient-level bootstrap p (from bootstrap_tests.py) and DeLong.
NO training: reads the saved 5-seed scores (experiments/results/ref/multi21/scores, env ref-linux-py38).
The folds of each seed are rebuilt as in run_all21_ref.py: default_rng(seed).permutation + KFold(10, shuffle, random_state=0).
Two comparisons: OvO+NLP cfg21 vs DyAM cfg21; OvO+NLP cfg21 vs DyAM cfg17 (same 247 patients, same folds).
Run bootstrap_tests.py first. Output: experiments/results/ref/single/seed5_tests.json, tables/table_seed5.tex, tables/table_seed5_boot.tex.     python seed5_tests.py   (from paper_1seed/)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R = ROOT / "experiments" / "results" / "ref"
M, S1 = R / "multi21" / "scores", R / "single21" / "scores"
SEEDS = [42, 7, 123, 2024, 31337]
lst = pd.read_csv(ROOT / "datasets" / "final_cohort_listing.csv").set_index("main_index")
ORDER = list(lst.index[lst["cohort"] == "discovery"])
lab = pd.read_csv(S1 / "21__dyam.csv", index_col=0)["label"]
lab = lab.loc[[p for p in ORDER if p in lab.index]]
y = lab.values.astype(int)
assert len(y) == 247


def _midrank(x):
    o = np.argsort(x); z = x[o]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1; i = j
    r = np.empty(n); r[o] = t
    return r


def delong_p(yy, s1, s2):
    """paired DeLong test on the pooled out-of-fold scores (patient level, ignores fold structure)"""
    pos, neg = yy == 1, yy == 0
    m, n = pos.sum(), neg.sum()
    v10, v01, a = [], [], []
    for s in (s1, s2):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(s)
        a.append((tz[pos].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((tz[pos] - tx) / n); v01.append(1 - (tz[neg] - ty) / m)
    S = np.cov(np.array(v10)) / m + np.cov(np.array(v01)) / n
    return float(2 * stats.norm.sf(abs((a[1] - a[0]) / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1]))))


def seed_aucs(cfg, arm):
    sc = pd.read_csv(M / f"{cfg:02d}__{arm}.csv", index_col=0).loc[lab.index]
    out, raw = {}, {}
    for sd in SEEDS:
        perm = np.random.default_rng(sd).permutation(len(y))
        fid = np.empty(len(y), int)
        for k, (_, te) in enumerate(KFold(10, shuffle=True, random_state=0).split(np.arange(len(y)))):
            fid[te] = k
        yp, s = y[perm], sc[f"seed_{sd}"].values[perm]
        out[sd] = (roc_auc_score(yp, s), np.array([roc_auc_score(yp[fid == k], s[fid == k]) for k in range(10)]), yp, s)
    return out


# (name, configuration of the OvO+NLP model, configuration of the DyAM comparator); 20 = IHC-A arm, 21 = IHC-G arm (BM2), 17 = best configuration of the original publication (single partition), 18 = best DyAM configuration on the mean of the five partitions (BM1)
CMP = [("OvO+NLP (configuration 21) vs DyAM (configuration 21, BM2)", 21, 21),
       ("OvO+NLP (configuration 21) vs DyAM (configuration 17)", 21, 17),
       ("OvO+NLP (configuration 21) vs DyAM (configuration 18)", 21, 18),
       ("OvO+NLP (configuration 20) vs DyAM (configuration 20)", 20, 20),
       ("OvO+NLP (configuration 20) vs DyAM (configuration 17)", 20, 17),
       ("OvO+NLP (configuration 20) vs DyAM (configuration 18)", 20, 18)]
BT5 = json.loads((R / "single" / "bootstrap_tests.json").read_text(encoding="utf-8"))["seed5"]   # written by bootstrap_tests.py
KEYS = ["21_vs_21", "21_vs_17", "21_vs_18", "20_vs_20", "20_vs_17", "20_vs_18"]


def fp(x):
    """bootstrap p: 3 decimals below 0.1; the floor 1/5000 is printed as < 0.001"""
    return "$<0.001$" if x < 0.001 else (f"{x:.3f}" if x < 0.1 else f"{x:.2f}")


res = []
for (name, nlp_cfg, base_cfg), key in zip(CMP, KEYS):
    NLP, base = seed_aucs(nlp_cfg, "ovo_nlp"), seed_aucs(base_cfg, "dyam")
    d = [NLP[s][0] - base[s][0] for s in SEEDS]
    p = [x["p"] for x in BT5["cmp"][key]["per_seed"]]      # patient-level bootstrap p of each partition
    pd_ = [delong_p(NLP[s][2], base[s][3], NLP[s][3]) for s in SEEDS]
    res.append(dict(name=name, key=key, delta=d, p_boot=p, p_delong=pd_, n_sig_delong=int(sum(x < .05 for x in pd_)), median_p_delong=float(np.median(pd_)), mean_delta=float(np.mean(d)),
                    n_sig=int(sum(x < .05 for x in p)), median_p=float(np.median(p)), pooled=BT5["cmp"][key]["pooled"],
                    pooled_base=[base[s][0] for s in SEEDS], pooled_nlp=[NLP[s][0] for s in SEEDS]))
    assert abs(res[-1]["pooled"]["delta"] - np.mean(d)) < 1e-9 or len(res[-1]["pooled"]["seeds"]) < 5
    print(name, [round(x, 3) for x in d], [round(x, 3) for x in p], res[-1]["n_sig"], round(res[-1]["median_p"], 3))
(R / "single" / "seed5_tests.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

rows = []
for r in res:
    rows.append(r"\multirow{3}{3.3cm}{%s} & $\Delta$AUC & " % r["name"] + " & ".join(f"{x:+.3f}" for x in r["delta"]) + f" & {r['mean_delta']:+.3f} \\\\")
    rows.append(r" & $p$ (bootstrap, patients) & " + " & ".join(fp(x) for x in r["p_boot"]) + f" & {r['n_sig']}/5 with $p<0.05$; median {r['median_p']:.2f} \\\\")
    rows.append(r" & $p$ (paired DeLong) & " + " & ".join(f"{x:.3f}" for x in r["p_delong"]) + f" & {r['n_sig_delong']}/5 with $p<0.05$; median {r['median_p_delong']:.2f} \\\\")
    rows.append(r"\midrule")
rows = rows[:-1]
T = r"""%% tables/table_seed5.tex  (GENERATED by seed5_tests.py - do not edit by hand)
\begin{table}[H]
\centering
\caption{Repeated random partitions for the comparisons of OvO+NLP with DyAM (configurations 21 and 20). For each of five seeds (the seed fixes the patient permutation that defines the
  10 folds) the table gives the difference of the pooled out-of-fold AUC, OvO+NLP minus the comparator, and two $p$ values, both two-sided and unadjusted for multiple comparisons: the patient-level bootstrap (5000 resamples of the 247 patients, both models on the same resample; Section~\ref{sec:stats}), and the paired DeLong test on the pooled predictions of the 247 patients
  (probably optimistic, because it treats the pooled predictions of ten fold models as those of one model). Both models of a comparison are evaluated on the same 247 patients. The seeds reuse the same patients, so the five
  $p$ values are not independent; they are combined in one bootstrap over the five partitions in Table~\ref{tab:seed5_boot}. The single partition of Table~\ref{tab:ovo_all21} (natural patient order) is a different partition from these five.}
\label{tab:seed5}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}p{3.3cm}lccccc p{2.7cm}@{}}
\toprule
Comparison & & 42 & 7 & 123 & 2024 & 31337 & Mean / summary \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\end{table}
"""
(HERE / "tables" / "table_seed5.tex").write_text(T.replace("@@BODY@@", "\n".join(rows)), encoding="utf-8")


def ci(r):
    return f"[{r['lo']:+.3f}, {r['hi']:+.3f}]"


rows = []
for r in res:
    q = r["pooled"]
    rows.append(f"{r['name']} & ${q['delta']:+.3f}$ & {ci(q)} & {fp(q['p'])} \\\\")
T2 = r"""%% tables/table_seed5_boot.tex  (GENERATED by seed5_tests.py - do not edit by hand)
\begin{table}[H]
\centering
\caption{Patient-level bootstrap over the five partitions of Table~\ref{tab:seed5} for OvO+NLP against DyAM. In each of 5000 resamples of the 247 patients (one resample shared by both models and by the five partitions)
  the difference of the pooled AUC, OvO+NLP minus the comparator, is computed in every partition and averaged over the five partitions; the table gives the mean difference in the original sample, the percentile 95\% interval of the resampled means
  and the two-sided bootstrap $p$ (unadjusted for multiple comparisons). The interval measures the variation due to the choice of patients, which is the same in the five partitions, and it is therefore wider than an interval that treated the five partitions as independent samples.}
\label{tab:seed5_boot}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}p{6.2cm}ccc@{}}
\toprule
Comparison (OvO+NLP vs DyAM) & Mean $\Delta$AUC & 95\% interval & $p$ \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\end{table}
"""
(HERE / "tables" / "table_seed5_boot.tex").write_text(T2.replace("@@BODY@@", "\n".join(rows)), encoding="utf-8")
(HERE / "tables" / "table_seed5_fold50.tex").unlink(missing_ok=True)      # the two-sample t test on 50 fold AUCs is replaced by Table table_seed5_boot
print("written")
