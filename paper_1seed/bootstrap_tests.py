"""Patient-level paired bootstrap tests of the AUC differences of paper_1seed (replaces the Wilcoxon signed-rank test on 10 fold AUCs and the
two-sample t test on 50 fold AUCs).  NO training: reads the stored out-of-fold scores (experiments/results/ref/{single,single21,multi21}/scores,
env ref-linux-py38); the analysis runs with any python that has numpy, pandas, scipy.

Method (one function, `boot`): B = 5000 resamples of the PATIENTS with replacement; one resample is shared by the two models (and by all seeds
of a multi-seed analysis); in every resample the pooled AUC of both models is recomputed and delta = AUC(B) - AUC(A) (mean over seeds when
several partitions are used). Reported: the point estimate, the percentile 95% interval and the two-sided p = 2 min(P*(delta <= 0), P*(delta >= 0))
with floor 1/B. Holm adjustment over the prespecified family of 6 and over the 17 OvO-vs-DyAM comparisons. Resampling rng: default_rng(0).
Out: experiments/results/ref/single/bootstrap_tests.json     python bootstrap_tests.py   (from paper_1seed/)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
R = HERE.parent / "experiments" / "results" / "ref"
S1, S21, M = R / "single" / "scores", R / "single21" / "scores", R / "multi21" / "scores"
SEEDS = [42, 7, 123, 2024, 31337]
B_ = 5000


def aucs(y, S):
    """pooled AUC of every column of S (n x k) against the binary labels y"""
    r = rankdata(S, axis=0)
    n1 = y.sum()
    return (r[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def boot(y, A, Bm):
    """paired patient bootstrap of mean_k [AUC(Bm[:, k]) - AUC(A[:, k])]; A, Bm are n x k score arrays"""
    point = float((aucs(y, Bm) - aucs(y, A)).mean())
    rng, out = np.random.default_rng(0), []
    for _ in range(B_):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(float((aucs(y[i], Bm[i]) - aucs(y[i], A[i])).mean()))
    out = np.array(out)
    p = max(2 * min((out <= 0).mean(), (out >= 0).mean()), 1 / len(out))
    return dict(delta=point, lo=float(np.percentile(out, 2.5)), hi=float(np.percentile(out, 97.5)), p=float(min(p, 1.0)))


def holm(ps):
    ps = np.array(ps, float)
    o = np.argsort(ps)
    adj, run = np.empty_like(ps), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return [float(x) for x in adj]


def single(a, b):
    """a, b: DataFrames (label, score) of one partition; patients that both contain"""
    idx = a.index.intersection(b.index)
    y = a.loc[idx, "label"].values.astype(int)
    r = boot(y, a.loc[idx, ["score"]].values, b.loc[idx, ["score"]].values)
    r["n"] = int(len(y))
    r["auc_a"], r["auc_b"] = float(aucs(y, a.loc[idx, ["score"]].values)[0]), float(aucs(y, b.loc[idx, ["score"]].values)[0])
    return r


def L(path):
    return pd.read_csv(path, index_col=0)


def c21(cfg, arm):
    return L(S21 / f"{cfg:02d}__{arm}.csv")


def multi(a, b):
    """a, b: (cfg, arm). Returns the per-seed bootstrap (each seed alone) and the bootstrap of the mean over the seeds without a missing score."""
    A, Bm = L(M / f"{a[0]:02d}__{a[1]}.csv"), L(M / f"{b[0]:02d}__{b[1]}.csv")
    lab = c21(a[0], "dyam")["label"]
    idx = A.index.intersection(Bm.index).intersection(lab.index)
    y_all = lab.loc[idx].values.astype(int)
    A, Bm = A.loc[idx], Bm.loc[idx]
    per_seed = []
    for s in SEEDS:
        ok = ~(A[f"seed_{s}"].isna() | Bm[f"seed_{s}"].isna()).values
        r = boot(y_all[ok], A.loc[ok, [f"seed_{s}"]].values, Bm.loc[ok, [f"seed_{s}"]].values)
        r.update(seed=s, n=int(ok.sum()))
        per_seed.append(r)
    keep = [s for s in SEEDS if not (A[f"seed_{s}"].isna().any() or Bm[f"seed_{s}"].isna().any())]
    pooled = boot(y_all, A[[f"seed_{s}" for s in keep]].values, Bm[[f"seed_{s}" for s in keep]].values)
    pooled.update(n=int(len(y_all)), seeds=keep)
    return dict(per_seed=per_seed, pooled=pooled)


out = {"method": "paired patient-level bootstrap, B = 5000, percentile 95% interval, two-sided p = 2 min(P*(d<=0), P*(d>=0)), floor 1/B, rng default_rng(0)", "single": {}}

# ---------------------------------------------------------------- single partition (natural order, the partition of the paper)
T = out["single"]
pre = {
    "cfg20_dyam: NLP vs labs": ((20, "dyam"), (20, "dyam_nlp")),
    "cfg20_ovo: NLP vs labs": ((20, "ovo"), (20, "ovo_nlp")),
    "cfg21_dyam: NLP vs labs": ((21, "dyam"), (21, "dyam_nlp")),
    "cfg21_ovo: NLP vs labs": ((21, "ovo"), (21, "ovo_nlp")),
    "cfg21: OvO+NLP vs DyAM+NLP": ((21, "dyam_nlp"), (21, "ovo_nlp")),
    "OvO+NLP (cfg 21) vs DyAM BM1 (cfg 18)": ((18, "dyam"), (21, "ovo_nlp")),
}
T["tests"] = {k: single(c21(*a), c21(*b)) for k, (a, b) in pre.items()}
for k, h in zip(T["tests"], holm([v["p"] for v in T["tests"].values()])):
    T["tests"][k]["p_holm"] = h
T["ovo_vs_dyam"] = {f"{i:02d}": single(c21(i, "dyam"), c21(i, "ovo")) for i in range(5, 22)}
for k, h in zip(T["ovo_vs_dyam"], holm([v["p"] for v in T["ovo_vs_dyam"].values()])):
    T["ovo_vs_dyam"][k]["p_holm"] = h
T["ovo_nlp_vs_dyam_labs"] = {str(c): single(c21(c, "dyam"), c21(c, "ovo_nlp")) for c in (20, 21)}      # last column of the 21-configuration table
T["ovo_nlp_vs_cfg17_dyam"] = single(c21(17, "dyam"), c21(21, "ovo_nlp"))
T["variants"] = {}
for arm, vs in (("IHC-A", ["nlp_raw", "nlppca16", "labs__nlp", "labs__nlppca16", "bioclinbertpca16"]), ("IHC-G", ["nlp_raw", "nlppca16"])):
    for v in vs:
        T["variants"][f"{arm}__{v}"] = single(L(S1 / f"{arm}__labs.csv"), L(S1 / f"{arm}__{v}.csv"))
for k, h in zip(T["variants"], holm([v["p"] for v in T["variants"].values()])):
    T["variants"][k]["p_holm"] = h

# ---------------------------------------------------------------- OvO+NLP against DyAM: this partition and the mean of five further random partitions
CMP = (("21_vs_17", 21, 17), ("21_vs_18", 21, 18), ("21_vs_21", 21, 21), ("20_vs_20", 20, 20), ("20_vs_17", 20, 17), ("20_vs_18", 20, 18))
T["ovo_nlp_vs_dyam_all"] = {n: single(c21(b, "dyam"), c21(a, "ovo_nlp")) for n, a, b in CMP}
out["seed5"] = {"cmp": {n: multi((b, "dyam"), (a, "ovo_nlp")) for n, a, b in CMP}}

(R / "single" / "bootstrap_tests.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def line(k, r):
    return f"{k:<42} d {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] p {r['p']:.4f}" + (f" holm {r['p_holm']:.3f}" if "p_holm" in r else "")


print("== single partition")
for k, v in T["tests"].items():
    print(line(k, v))
for k, v in T["ovo_vs_dyam"].items():
    print(line("ovo-dyam cfg " + k, v))
print(line("OvO+NLP cfg21 - DyAM cfg17", T["ovo_nlp_vs_cfg17_dyam"]))
for k, v in T["ovo_nlp_vs_dyam_labs"].items():
    print(line("OvO+NLP - DyAM labs cfg " + k, v))
for k, v in T["variants"].items():
    print(line("variant " + k, v))

print("== five partitions (pooled over seeds; per-seed p)")
for k, v in out["seed5"]["cmp"].items():
    print(line("OvO+NLP vs DyAM " + k, v["pooled"]), [round(x["p"], 3) for x in v["per_seed"]])
