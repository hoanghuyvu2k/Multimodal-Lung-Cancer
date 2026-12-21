"""One partition (original protocol: seed 42, natural patient order) in ref-linux-py38, for the single-partition paper.

  Source order = the order of the 21 combinations (radiomics, pathology, genomics, PD-L1, clinical). The order changes the weight initialisation and therefore the AUC;
  this is the order that produced the numbers in the paper and the thesis (fixed 2026-11-29; the earlier version used V.BASE and gave different numbers).
  1) 11 clinical variants (IHC-A arm: 7, IHC-G arm: 4) with DyAM `train`, filter ctx.rad_filters: AUC (+DeLong CI), C-index, Cox HR, KM chi2 (median).
  2) BM1 (Rad+IHC-G+Gen+PDL1) x {DyAM, OvO, NLP+DyAM, NLP+OvO}: AUC + DeLong CI, scores saved.

    run_ref.sh experiments/reference_env/run_single_partition_ref.py
    run_ref.sh experiments/reference_env/run_single_partition_ref.py --alt-order   # part 1 only, sources ordered radiomics,
                                                                                # genomics, PD-L1, pathology, clinical
Output: experiments/results/ref/single/{single_partition.json, scores/*.csv}
        --alt-order: experiments/results/ref/single/{single_partition_altorder.json, scores_altorder/*.csv}
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1])); sys.path.insert(0, str(_HERE.parents[2]))

from common import benchmarks as B                                          # noqa: E402
from common.data_setup import load_all                                      # noqa: E402
from nlp_verify import verify_nlp_5seed as V                                # noqa: E402
from nlp_verify.verify_nlp_variants import ARMS, VARIANTS, add_pca16, slug  # noqa: E402
from nlp_verify.nlp_modality import add_nlp_modality                        # noqa: E402
from allcombo.run_paper_combos import PAPER_COMBOS, make_filter             # noqa: E402
from allcombo.run_combo import train as train_dyam                          # noqa: E402
from allcombo.run_ovo_singlerun import train_ovo_safe                       # noqa: E402
from lung_helpers import (auc_roc_ci, compute_cindex, compute_multivariate_cox, get_training_data)   # noqa: E402

OUT = _HERE.parents[1] / "results" / "ref" / "single"
(OUT / "scores").mkdir(parents=True, exist_ok=True)
BIO = _HERE.parents[2] / "datasets" / "bioclin_embed_v2.parquet"


def add_bio(ctx, name="cnl_bioclin"):
    df = pd.read_parquet(BIO)
    ctx.modality_MASK[name] = False
    ctx.modality_MASK.loc[df.index, name] = True
    ctx.modality_dict[name] = df


def main():
    alt = "--alt-order" in sys.argv
    name_json = "single_partition_altorder.json" if alt else "single_partition.json"
    scores = OUT / ("scores_altorder" if alt else "scores")
    scores.mkdir(parents=True, exist_ok=True)
    ctx = load_all()
    add_nlp_modality(ctx)
    add_pca16(ctx, "cnl_nlp", "cnl_nlp_pca16")
    add_bio(ctx)
    add_pca16(ctx, "cnl_bioclin", "cnl_bioclin_pca16")
    clin = V.load_clinical()
    res = {"clinical_variants": {}, "bm1": {}}

    RADM = ["rad_lesion_pc", "rad_lesion_pl", "rad_lesion_ln"]
    BASE_ORD = {"IHC-A": ["path_ihc_pdl1", "gen_driver_mut_amp", "cnl_pdl1_score"],
                "IHC-G": ["path_ihc_glcm", "gen_driver_mut_amp", "cnl_pdl1_score"]}
    for arm, arm_mod in ARMS.items():
        for name, extra, no_scale in VARIANTS:
            if (arm, name) not in V.PAPER_AUC:
                continue
            mods = (V.BASE + [arm_mod] + extra) if alt else (RADM + BASE_ORD[arm] + extra)
            data, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
            params = dict(B.MODEL_PARAMS)
            params["no_scale"] = [mods.index(m) for m in no_scale if m in mods]
            summ, _ = train_dyam(data, mask, labels, ctx.rad_filters, params, folds=B.FOLDS, seed=42)
            y, s = summ["label"].astype(float).values, summ["score"].astype(float).values
            auc, ci = auc_roc_ci(y, s, 0.95)
            try:
                hr = float(compute_multivariate_cox(summ, clin).summary.loc["score", "exp(coef)"])
            except Exception:
                hr = float("nan")
            r = {"auc": float(auc), "auc_ci": [float(ci[0]), float(ci[1])], "cindex": float(compute_cindex(summ, clin)), "cox_hr": hr,
                 "km_chi2": V.km_chi2(summ, clin)}
            res["clinical_variants"][f"{arm}__{slug(name)}"] = r
            summ[["label", "score"]].to_csv(scores / f"{arm}__{slug(name)}.csv")
            print(f"[single] {arm} {name}: AUC {auc:.4f} C {r['cindex']:.3f} HR {hr:.2f} KM {r['km_chi2']:.1f}", flush=True)
            (OUT / name_json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    if alt:
        print("DONE")
        return

    mods0, ftype = next((m, f) for lb, m, f in PAPER_COMBOS if lb == "Rad+IHC-G+Gen+PDL1")
    base = [m for m in mods0 if m != "cnl_dem_labs"]
    for nm, fn, mods in (("dyam", train_dyam, mods0), ("ovo", train_ovo_safe, mods0), ("dyam_nlp", train_dyam, base + ["cnl_nlp"]),
                         ("ovo_nlp", train_ovo_safe, base + ["cnl_nlp"])):
        data, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
        params = dict(B.MODEL_PARAMS)
        params["no_scale"] = [mods.index("cnl_nlp")] if "cnl_nlp" in mods else []
        summ, _ = fn(data, mask, labels, make_filter(ftype, ctx), params, folds=B.FOLDS, seed=42)
        y, s = summ["label"].astype(float).values, summ["score"].astype(float).values
        auc, ci = auc_roc_ci(y, s, 0.95)
        res["bm1"][nm] = {"auc": float(auc), "auc_ci": [float(ci[0]), float(ci[1])]}
        summ[["label", "score"]].to_csv(OUT / "scores" / f"bm1_{nm}.csv")
        print(f"[single] BM1 {nm}: AUC {auc:.4f} [{ci[0]:.3f}, {ci[1]:.3f}]", flush=True)
        (OUT / "single_partition.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("DONE")


if __name__ == "__main__":
    main()
