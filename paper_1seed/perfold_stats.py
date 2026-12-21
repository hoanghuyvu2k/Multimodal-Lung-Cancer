"""Per-fold AUC (mean, SD) and fold-paired Wilcoxon signed-rank tests for paper_1seed. NO retraining: reads the saved scores.

Convention (matches train()): the folds are built on the patients of THAT configuration (natural order of the discovery cohort, filtered to the patients
in the score file), KFold(10, shuffle=True, random_state=0). Two models of the same configuration have the same patients => the same folds => valid pairing.
Original scores: ref-linux-py38, one partition, seed 42. The statistical analysis runs in a Windows Python from the saved scores.
Output: experiments/results/ref/single/perfold_stats.json  (the single source for the tables, figures and text).
    python perfold_stats.py   (from paper_1seed/)
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "experiments" / "results"
R = RES / "ref"
S21, S1 = R / "single21" / "scores", R / "single" / "scores"
OUT = R / "single" / "perfold_stats.json"

_LST = pd.read_csv(ROOT / "datasets" / "final_cohort_listing.csv").set_index("main_index")
ORDER = list(_LST.index[_LST["cohort"] == "discovery"])
assert len(ORDER) == 247
_cache = {}


def load(path):
    if path not in _cache:
        d = pd.read_csv(path, index_col=0)
        _cache[path] = d.loc[[p for p in ORDER if p in d.index]]
    return _cache[path]


def fold_ids(index):
    """Fold of each patient when splitting the patients of the configuration itself (as in train())."""
    f = {}
    for k, (_, te) in enumerate(KFold(10, shuffle=True, random_state=0).split(np.arange(len(index)))):
        for i in te:
            f[index[i]] = k
    return f


def stat(path):
    d = load(path)
    f = fold_ids(list(d.index))
    fid = np.array([f[p] for p in d.index])
    aucs = [roc_auc_score(d["label"].values[fid == k], d["score"].values[fid == k]) for k in range(10)]
    return {"n": int(len(d)), "pooled": float(roc_auc_score(d["label"], d["score"])), "fold_mean": float(np.mean(aucs)),
            "fold_sd": float(np.std(aucs, ddof=1)), "folds": [float(a) for a in aucs]}


def signed_rank(a, b):
    """Two-sided Wilcoxon signed-rank test, B - A, paired by fold."""
    fa, fb = np.array(a["folds"]), np.array(b["folds"])
    diff = fb - fa
    p = None if not np.any(diff != 0) else float(stats.wilcoxon(fb, fa).pvalue)
    return {"n": a["n"], "pooled_a": a["pooled"], "pooled_b": b["pooled"], "delta_pooled": b["pooled"] - a["pooled"],
            "mean_diff_folds": float(diff.mean()), "folds_b_higher": int((diff > 0).sum()), "p_signed_rank": p}


def holm(ps):
    ps = np.array([1.0 if p is None else p for p in ps])
    o = np.argsort(ps)
    adj, run = np.empty_like(ps), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return [float(x) for x in adj]


out = {"cfg": {}, "variants": {}, "tests": {}, "ovo_vs_dyam": {}, "variant_tests": {}}
for f in sorted(S21.glob("*.csv")):
    out["cfg"][f.stem] = stat(f)
for f in sorted(S1.glob("IHC-*.csv")):
    out["variants"][f.stem] = stat(f)

# --- check the pooled AUC against the numbers in the current table (catches a wrong file / wrong order) ---
Rall = {}
for f in sorted(glob.glob(str(RES / "ref_all21_part*.json"))):
    Rall.update(json.load(open(f, encoding="utf-8")))
K = ["TMB", "PDL1", "IHC-A", "Gen", "Rad", "Rad-LU", "TMB+PDL1", "PDL1+Gen", "Rad+IHC-A", "Rad+IHC-G", "Rad+Gen", "IHC-A+Gen",
     "IHC-G+Gen", "Rad+IHC-A+Gen", "Rad+IHC-G+Gen", "Rad+IHC-A+MutAmp", "Rad+IHC-A+Gen+PDL1", "Rad+IHC-G+Gen+PDL1",
     "Rad+IHC-A+Gen+TMB+PDL1", "Rad+IHC-A+Gen+PDL1+Labs", "Rad+IHC-G+Gen+PDL1+Labs"]    # configuration order of table 3
for i, c in enumerate(K, 1):
    for m in ("dyam", "ovo") + (("dyam_nlp", "ovo_nlp") if c.endswith("+Labs") else ()):
        got, ref = out["cfg"][f"{i:02d}__{m}"]["pooled"], Rall[c][m]["single_run"]
        assert abs(got - ref) < 5e-4, (c, m, got, ref)
SV = json.load(open(R / "single" / "single_partition.json", encoding="utf-8"))["clinical_variants"]
for k, v in out["variants"].items():
    assert abs(v["pooled"] - SV[k]["auc"]) < 5e-4, (k, v["pooled"], SV[k]["auc"])

C = out["cfg"]
# --- prespecified comparisons ---
pre = {
    "cfg20_dyam: NLP vs labs": (C["20__dyam"], C["20__dyam_nlp"]),
    "cfg20_ovo: NLP vs labs": (C["20__ovo"], C["20__ovo_nlp"]),
    "cfg21_dyam: NLP vs labs": (C["21__dyam"], C["21__dyam_nlp"]),
    "cfg21_ovo: NLP vs labs": (C["21__ovo"], C["21__ovo_nlp"]),
    "cfg21: OvO+NLP vs DyAM+NLP": (C["21__dyam_nlp"], C["21__ovo_nlp"]),
    "OvO+NLP (cfg 21) vs DyAM BM1 (cfg 18)": (C["18__dyam"], C["21__ovo_nlp"]),
}
for k, (a, b) in pre.items():
    assert a["n"] == b["n"] == 247
    out["tests"][k] = signed_rank(a, b)
adj = holm([v["p_signed_rank"] for v in out["tests"].values()])
for v, a in zip(out["tests"].values(), adj):
    v["p_holm"] = a

# --- OvO vs DyAM, 21 configurations (supplementary table) ---
for i in range(1, 22):
    out["ovo_vs_dyam"][f"{i:02d}"] = signed_rank(C[f"{i:02d}__dyam"], C[f"{i:02d}__ovo"])

# --- Tables 4-5: clinical encodings vs numeric labs (DyAM) ---
V = out["variants"]
for arm, vs in (("IHC-A", ["nlp_raw", "nlppca16", "labs__nlp", "labs__nlppca16", "bioclinbertpca16"]), ("IHC-G", ["nlp_raw", "nlppca16"])):
    for v in vs:
        out["variant_tests"][f"{arm}__{v}"] = signed_rank(V[f"{arm}__labs"], V[f"{arm}__{v}"])

OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("pooled AUC matches the table: OK")
for k, v in out["tests"].items():
    print(f"{k:42s} pooled {v['pooled_a']:.3f}->{v['pooled_b']:.3f}  fold-mean diff {v['mean_diff_folds']:+.3f}  B>A {v['folds_b_higher']}/10  p {v['p_signed_rank']:.3f}  holm {v['p_holm']:.3f}")
ps = [v["p_signed_rank"] for v in out["ovo_vs_dyam"].values() if v["p_signed_rank"] is not None]
print("OvO vs DyAM:", len(ps), "comparisons, p<0.05:", sum(p < 0.05 for p in ps), " smallest p", min(ps))
for k, v in out["variant_tests"].items():
    print(f"{k:28s} diff {v['mean_diff_folds']:+.3f} p {v['p_signed_rank']:.3f}")
for k in ("18__dyam", "21__ovo_nlp", "17__dyam", "21__dyam_nlp"):
    print(k, {a: round(b, 3) for a, b in C[k].items() if a in ("pooled", "fold_mean", "fold_sd")})
