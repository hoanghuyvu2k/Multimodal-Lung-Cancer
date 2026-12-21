"""Train and evaluate one model on one data configuration (10-fold cross-validation, discovery cohort, n = 247).

Run it in the reference environment so the numbers match the thesis and the paper:

    bash experiments/reference_env/run_ref.sh train.py --list
    bash experiments/reference_env/run_ref.sh train.py --config 17 --model dyam
    bash experiments/reference_env/run_ref.sh train.py --config 21 --model noam --five
    bash experiments/reference_env/run_ref.sh train.py --modalities rad_lesion_pc path_ihc_glcm cnl_pdl1_score --model ovo

Models (as in the thesis):
    dyam      DyAM, cooperative attention, numeric clinical variables
    ovo       DyAM-OvO, one-versus-others (competitive) attention
    dyam_nlp  DyAM-NLP, the 13 clinical variables replaced by the clinical embedding
    noam      NOAM = OvO attention + clinical embedding (the proposed model)

The default run is the protocol of the thesis: one partition, KFold(10, shuffle=True, random_state=0) on the patients in their
natural file order, seed 42. --five adds the five further partitions (labels permuted with seeds 42, 7, 123, 2024, 31337).
Output: the AUC with its 95% DeLong interval, and a CSV of the out-of-fold scores (one row per patient: label, score, fold).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from sklearn.metrics import roc_auc_score                         # noqa: E402
from lung_helpers import auc_roc_ci, get_training_data              # noqa: E402
from common import benchmarks as B                                  # noqa: E402
from common.data_setup import load_all                              # noqa: E402
from nlp_verify.nlp_modality import add_nlp_modality                # noqa: E402
from allcombo.run_paper_combos import PAPER_COMBOS                  # noqa: E402
from allcombo.run_combo import train as train_dyam                  # noqa: E402
from allcombo.run_ovo_singlerun import train_ovo_safe               # noqa: E402

MODELS = {"dyam": (train_dyam, False), "ovo": (train_ovo_safe, False),
          "dyam_nlp": (train_dyam, True), "noam": (train_ovo_safe, True)}
MODALITIES = {
    "rad_lesion_pc": "CT radiomics, primary/parenchymal lesion (PC)",
    "rad_lesion_pl": "CT radiomics, pleural lesion (PL)",
    "rad_lesion_ln": "CT radiomics, lymph node (LN)",
    "rad_lesion_lu": "CT radiomics, largest lesion of any site (Rad-LU)",
    "path_ihc_pdl1": "pathology IHC-A",
    "path_ihc_glcm": "pathology IHC-G",
    "gen_driver_mut_amp": "genomics: TMB + driver mutations/amplifications (Gen)",
    "gen_driver_non_tmb": "genomics without TMB (MutAmp)",
    "gen_driver_tmb": "TMB only",
    "cnl_pdl1_score": "PD-L1 tumor proportion score",
    "cnl_dem_labs": "13 clinical variables (numeric)",
    "cnl_nlp": "clinical embedding (384-d sentence embedding of the 13 clinical variables)",
}
RAD_POS = {"rad_lesion_pc": 0, "rad_lesion_pl": 1, "rad_lesion_ln": 2, "rad_lesion_lu": 3}
STORED = ROOT / "experiments" / "results"


def radiomics_filters(mods, ctx):
    """Per-fold feature selection of every radiomics modality, keyed by its position in `mods`."""
    return {pos: ctx.rad_filters_lu[RAD_POS[m]] for pos, m in enumerate(mods) if m in RAD_POS}


def with_embedding(mods):
    """NLP models: the numeric clinical variables are replaced by the clinical embedding (added if they are absent)."""
    return [m for m in mods if m != "cnl_dem_labs"] + ["cnl_nlp"]


def stored_result(label, model):
    for f in sorted(STORED.glob("ref_all21_part*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if label in d:
            return d[label][{"noam": "ovo_nlp"}.get(model, model)]
    return None


def auc(summ):
    return float(roc_auc_score(summ["label"].astype(float), summ["score"].astype(float)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list the 21 configurations and the modality names, then exit")
    ap.add_argument("--config", type=int, help="configuration number 1-21 (as in the thesis tables)")
    ap.add_argument("--modalities", nargs="+", help="custom list of modality names (see --list)")
    ap.add_argument("--model", choices=list(MODELS), default="noam")
    ap.add_argument("--five", action="store_true", help="also run the five further partitions (mean and SD)")
    ap.add_argument("--out", help="CSV for the out-of-fold scores (default: experiments/results/train_<config>_<model>.csv)")
    a = ap.parse_args()

    if a.list:
        print("Configurations (--config N):")
        for i, (label, mods, _) in enumerate(PAPER_COMBOS, 1):
            print(f"  {i:>2}  {label:<26} {' '.join(mods)}")
        print("\nModalities (--modalities ...):")
        for k, v in MODALITIES.items():
            print(f"  {k:<20} {v}")
        return
    if (a.config is None) == (a.modalities is None):
        ap.error("give either --config N or --modalities ...")

    if a.config is not None:
        if not 1 <= a.config <= len(PAPER_COMBOS):
            ap.error(f"--config must be 1-{len(PAPER_COMBOS)}")
        label, mods, _ = PAPER_COMBOS[a.config - 1]
        name = f"{a.config:02d}"
    else:
        unknown = [m for m in a.modalities if m not in MODALITIES]
        if unknown:
            ap.error(f"unknown modalities {unknown}; see --list")
        label, mods, name = "+".join(a.modalities), list(a.modalities), "custom"

    train_fn, nlp = MODELS[a.model]
    if nlp:
        mods = with_embedding(mods)
    print(f"configuration: {label}\nmodel: {a.model}\nmodalities: {mods}", flush=True)

    ctx = load_all()
    if "cnl_nlp" in mods:
        add_nlp_modality(ctx)
    data, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
    params = dict(B.MODEL_PARAMS)
    params["no_scale"] = [mods.index("cnl_nlp")] if "cnl_nlp" in mods else []   # the embedding must not be rescaled
    if len(mods) == 1:
        params["attention_gate_enabled"] = False
    l1 = radiomics_filters(mods, ctx)
    print(f"patients: {len(labels)} (no response: {int(labels['label'].sum())})", flush=True)

    summ, _ = train_fn(data, mask, labels, l1, params, folds=B.FOLDS, seed=42)
    a_single, ci = auc_roc_ci(summ["label"].astype(float).values, summ["score"].astype(float).values, 0.95)
    print(f"\nAUC (thesis partition, seed 42) = {a_single:.6f}  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    if a.config is not None:
        ref = stored_result(label, a.model)
        if ref is not None:
            print(f"stored result of the thesis run  = {ref['single_run']:.6f}")

    out = Path(a.out) if a.out else STORED / f"train_{name}_{a.model}.csv"
    summ[["label", "score", "fold"]].to_csv(out, index_label="main_index")
    print(f"out-of-fold scores: {out}")

    if a.five:
        per = []
        for sd in B.SEEDS:
            shuffled = labels.iloc[np.random.default_rng(sd).permutation(len(labels))]
            s, _ = train_fn(data, mask, shuffled, l1, params, folds=B.FOLDS, seed=sd)
            per.append(auc(s))
            print(f"  partition seed {sd:>5}: AUC {per[-1]:.4f}", flush=True)
        print(f"five partitions: mean {np.mean(per):.4f}, SD {np.std(per, ddof=1):.4f}")
        if a.config is not None and ref is not None:
            print(f"stored result of the thesis run: mean {ref['mean']:.4f}, SD {ref['sd']:.4f}")


if __name__ == "__main__":
    main()
