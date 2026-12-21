"""Context experiment for the NLP encoding (2026-12-19). Runs on Windows (needs sentence-transformers).
Builds clinical sources with the same 13 values written in different ways:
  sentence : the full sentence of the paper (df_to_text_prompts); must reproduce the original cache
  keyval   : "age: 69; pack-years: 48.0; ..." (variable name + value, not a sentence)
  values   : "69; 48.0; 1.0; ..." (values only, same order, no names, no sentence)
  randproj : 13 variables (RobustScaler, fitted without labels on the 247) x a fixed 13x384 Gaussian matrix (seed 0), L2-normalised
Writes experiments/results/context_test/{sentence,keyval,values,randproj}.parquet and prompts_example.txt"""
import glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from lung_helpers import get_clinical_table_v2
from clinical_nlp_embedding import df_to_text_prompts
from sentence_transformers import SentenceTransformer

DS = CODE / "datasets"
OUT = CODE / "experiments" / "results" / "context_test"
COLS = ["age", "pack_years", "ecog", "albumin", "dnlr", "brain_mets", "liver_mets", "tumor_burden",
        "therapy_line", "recieves_combo_therapy", "site_lung", "recieves_pdl1_therapy", "hist_adeno"]
cohort = pd.read_csv(DS / "final_cohort_listing.csv").set_index("main_index")
csv = glob.glob(str(DS / "18193MSKMINDProjectM*WITH-TB*.csv"))[0]
df = get_clinical_table_v2(csv, "dmp_pt_id", cohort[cohort.cohort == "discovery"])[COLS].astype(float)

def fmt(r):
    """same values and number formatting as df_to_text_prompts"""
    r = r.fillna(0)
    yn = lambda v: "yes" if v == 1 else "no"
    return [("age", f"{int(r.age)}"), ("pack-years", f"{r.pack_years}"), ("ECOG", f"{r.ecog}"),
            ("albumin", f"{r.albumin:.2f}"), ("dNLR", f"{r.dnlr:.2f}"), ("tumor burden", f"{r.tumor_burden:.2f}"),
            ("adenocarcinoma", yn(r.hist_adeno)), ("lung site", yn(r.site_lung)),
            ("brain metastasis", yn(r.brain_mets)), ("liver metastasis", yn(r.liver_mets)),
            ("therapy line", f"{int(r.therapy_line)}"), ("combination therapy", yn(r.recieves_combo_therapy)),
            ("prior PD-L1 therapy", yn(r.recieves_pdl1_therapy))]
def num(v):
    return "1" if v == "yes" else ("0" if v == "no" else v)
P = {
    "sentence": df_to_text_prompts(df),
    "keyval": ["; ".join(f"{k}: {v}" for k, v in fmt(r)) for _, r in df.iterrows()],
    "values": ["; ".join(num(v) for _, v in fmt(r)) for _, r in df.iterrows()],
}
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
with open(OUT / "prompts_example.txt", "w", encoding="utf-8") as f:
    for k, p in P.items():
        f.write(f"{k}: {p[0]}\n")
        print(k, "|", p[0])
cache = pd.read_parquet(DS / "nlp_clinical_embed.parquet")
for k, p in P.items():
    e = pd.DataFrame(model.encode(p, show_progress_bar=False), index=df.index)
    if k == "sentence":
        d = np.abs(e.loc[cache.index].values - cache.values).max()
        print("sentence vs original cache, max difference: %.2e" % d)
        assert d < 1e-4
    e.columns = [f"nlp_{i}" for i in range(e.shape[1])]
    e.to_parquet(OUT / f"{k}.parquet")
X = RobustScaler().fit_transform(df.fillna(0).values)
W = np.random.default_rng(0).normal(0, 1 / np.sqrt(384), (13, 384))
Z = X @ W
Z /= np.linalg.norm(Z, axis=1, keepdims=True)
pd.DataFrame(Z, index=df.index, columns=[f"nlp_{i}" for i in range(384)]).to_parquet(OUT / "randproj.parquet")
print("xong", df.shape)
