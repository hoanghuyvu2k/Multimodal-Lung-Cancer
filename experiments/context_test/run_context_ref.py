"""Context experiment for the NLP encoding (2026-12-19). Runs in ref-linux-py38 via run_ref.sh.
Clinical sources: labs13 | sentence | keyval | values | randproj (see make_context.py), x DyAM, OvO,
x the configurations with a clinical source (20, 21) + the clinical source alone (DyAM only).
single = seed 42, natural order; multi = 5 seeds with label permutation (as in run_clin16_ref.py).
Prespecified criterion: supports "thanks to context" if sentence > values AND sentence > randproj in >= 3/4 cells (cfg x model, mean of 5 seeds)
and the 95% bootstrap (single) of sentence - values or sentence - randproj excludes 0 in >= 2/4 cells."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(CODE / "experiments")]
from common import benchmarks as B
from common.data_setup import load_all
from lung_helpers import get_training_data
from allcombo.run_combo import train as train_dyam
from allcombo.run_ovo_singlerun import train_ovo_safe
from allcombo.run_paper_combos import PAPER_COMBOS

SRC = CODE / "experiments" / "results" / "context_test"
OUT = SRC
ctx = load_all()
idx = ctx.df_outcomes.index
for k in ["sentence", "keyval", "values", "randproj"]:
    df = pd.read_parquet(SRC / f"{k}.parquet"); df.index = df.index.astype(str)
    assert set(idx.astype(str)) == set(df.index), k
    ctx.modality_dict[f"nlp_{k}"] = df.loc[idx.astype(str)].set_index(idx)
    ctx.modality_MASK[f"nlp_{k}"] = True

ARMS = {"labs13": "cnl_dem_labs", "sentence": "nlp_sentence", "keyval": "nlp_keyval", "values": "nlp_values", "randproj": "nlp_randproj"}
CONFIGS = {l: [m for m in mods if m != "cnl_dem_labs"] for l, mods, _ in PAPER_COMBOS if "cnl_dem_labs" in mods}
CONFIGS["Clin-only"] = []
print("configs:", list(CONFIGS), flush=True)
MODELS = {"dyam": train_dyam, "ovo": train_ovo_safe}

def run(fn, mods, seed, shuffle):
    data, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
    params = dict(B.MODEL_PARAMS)
    params["no_scale"] = [i for i, m in enumerate(mods) if "nlp" in m]
    if len(mods) == 1:
        params["attention_gate_enabled"] = False
    if shuffle:
        labels = labels.iloc[np.random.default_rng(seed).permutation(len(labels))]
    s, _ = fn(data, mask, labels, ctx.rad_filters if len(mods) > 1 else {}, params, folds=B.FOLDS, seed=seed)
    return pd.Series(s["score"].astype(float).values, index=s.index)

y = ctx.df_outcomes["label"].astype(float)
auc = lambda s: float(roc_auc_score(y.loc[s.index], s))
res, scores = {}, {}
for cfg, base in CONFIGS.items():
    for mname, fn in MODELS.items():
        if cfg == "Clin-only" and mname == "ovo":
            continue
        for arm, mod in ARMS.items():
            mods = base + [mod]
            single = run(fn, mods, 42, False)
            multi = [auc(run(fn, mods, sd, True)) for sd in B.SEEDS]
            key = f"{cfg}|{mname}|{arm}"
            scores[key] = single
            res[key] = {"single": auc(single), "mean5": float(np.mean(multi)), "sd5": float(np.std(multi, ddof=1)), "seeds": multi, "n": len(single)}
            print(f"RES {key:50s} single {res[key]['single']:.4f}  5seed {res[key]['mean5']:.4f}+-{res[key]['sd5']:.4f}", flush=True)
            json.dump(res, open(OUT / "results.json", "w"), indent=1)
pd.DataFrame(scores).to_parquet(OUT / "scores_single.parquet")

rng = np.random.default_rng(0)
for key in [k for k in res if k.endswith("|sentence")]:
    pre = key[:-len("sentence")]
    a = scores[key]; yy = y.loc[a.index].values
    for other in ["labs13", "keyval", "values", "randproj"]:
        b = scores[pre + other].reindex(a.index)
        d = []
        while len(d) < 5000:
            i = rng.integers(0, len(yy), len(yy))
            if 0 < yy[i].sum() < len(i):
                d.append(roc_auc_score(yy[i], a.values[i]) - roc_auc_score(yy[i], b.values[i]))
        r = res[key].setdefault("vs", {})
        r[other] = {"delta_single": res[key]["single"] - res[pre + other]["single"],
                    "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    "delta_mean5": res[key]["mean5"] - res[pre + other]["mean5"],
                    "seeds_pos": int(sum(x > z for x, z in zip(res[key]["seeds"], res[pre + other]["seeds"])))}
        print(f"DELTA {key:45s} - {other:9s} single {r[other]['delta_single']:+.4f} CI95 [{r[other]['ci95'][0]:+.4f}, {r[other]['ci95'][1]:+.4f}]  mean5 {r[other]['delta_mean5']:+.4f}  seeds+ {r[other]['seeds_pos']}/5", flush=True)
json.dump(res, open(OUT / "results.json", "w"), indent=1)
print("DONE")
