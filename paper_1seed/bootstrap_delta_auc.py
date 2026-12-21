"""Paired patient-level bootstrap 95% CI of the difference in pooled out-of-fold AUC (paper_1seed, single partition, seed 42 natural order).
NO training: reads the saved out-of-fold scores (experiments/results/ref/single/scores, single21/scores; env ref-linux-py38).
Each bootstrap sample resamples patients (with replacement) and computes the AUC of BOTH models on the same sample -> 2.5-97.5 percentile CI of the delta; B = 5000, rng seed 0.
Output: experiments/results/ref/single/bootstrap_delta_auc.json and a printed table.      python bootstrap_delta_auc.py   (from paper_1seed/)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
R = HERE.parent / "experiments" / "results" / "ref"
S1, S21 = R / "single" / "scores", R / "single21" / "scores"
B = 5000


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def load(path):
    return pd.read_csv(path, index_col=0)


def boot(a, b, name):
    """a, b: DataFrames with label, score; delta = AUC(b) - AUC(a) on the patients both contain"""
    idx = a.index.intersection(b.index)
    y = a.loc[idx, "label"].values.astype(int)
    sa, sb = a.loc[idx, "score"].values, b.loc[idx, "score"].values
    rng = np.random.default_rng(0)
    d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(auc(y[i], sb[i]) - auc(y[i], sa[i]))
    d = np.array(d)
    pt = auc(y, sb) - auc(y, sa)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(name=name, n=int(len(y)), auc_a=float(auc(y, sa)), auc_b=float(auc(y, sb)), delta=float(pt), lo=float(lo), hi=float(hi), excludes_zero=bool(lo > 0 or hi < 0))


res = []
# 1. clinical encodings against numeric labs, DyAM, the two pathology arms (Tables 3, 4, S1)
for arm, vs in (("IHC-A", ["nlp_raw", "nlppca16", "labs__nlp", "labs__nlppca16", "bioclinbertpca16"]), ("IHC-G", ["nlp_raw", "nlppca16"])):
    for v in vs:
        res.append(dict(group="NLP vs labs (DyAM)", **boot(load(S1 / f"{arm}__labs.csv"), load(S1 / f"{arm}__{v}.csv"), f"{arm} arm: {v} vs labs")))
# 2. NLP raw against labs for OvO, configurations 20 and 21
for cfg, arm in ((20, "IHC-A"), (21, "IHC-G")):
    res.append(dict(group="NLP vs labs (OvO)", **boot(load(S21 / f"{cfg:02d}__ovo.csv"), load(S21 / f"{cfg:02d}__ovo_nlp.csv"), f"{arm} arm (cfg {cfg}): OvO+NLP vs OvO+labs")))
# 3. OvO against DyAM without NLP, configurations with more than one source
for cfg in range(5, 22):
    res.append(dict(group="OvO vs DyAM", **boot(load(S21 / f"{cfg:02d}__dyam.csv"), load(S21 / f"{cfg:02d}__ovo.csv"), f"cfg {cfg}: OvO vs DyAM")))
# 4. headline comparisons with NLP
for cfg in (20, 21):
    res.append(dict(group="headline", **boot(load(S21 / f"{cfg:02d}__dyam.csv"), load(S21 / f"{cfg:02d}__ovo_nlp.csv"), f"cfg {cfg}: OvO+NLP vs DyAM (labs)")))
    res.append(dict(group="headline", **boot(load(S21 / f"{cfg:02d}__dyam_nlp.csv"), load(S21 / f"{cfg:02d}__ovo_nlp.csv"), f"cfg {cfg}: OvO+NLP vs DyAM+NLP")))
res.append(dict(group="headline", **boot(load(S21 / "17__dyam.csv"), load(S21 / "21__ovo_nlp.csv"), "OvO+NLP (cfg 21) vs DyAM cfg 17")))
(R / "single" / "bootstrap_delta_auc.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
for r in res:
    print(f"{r['group']:<20} {r['name']:<42} n={r['n']:>3} {r['auc_a']:.3f}->{r['auc_b']:.3f}  d={r['delta']:+.3f}  95% CI [{r['lo']:+.3f}, {r['hi']:+.3f}] {'*' if r['excludes_zero'] else ''}")
print("CI excludes 0:", sum(r["excludes_zero"] for r in res), "of", len(res))
