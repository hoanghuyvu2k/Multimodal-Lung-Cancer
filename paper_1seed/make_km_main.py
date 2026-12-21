"""Figures for the SINGLE-PARTITION paper (seed 42, natural order; ref-linux-py38). Run from paper_1seed/:  python make_figs_single.py
Figure 3 is made by generate_fig3_demo.py (reads the same JSON). Here: Figure 4 (KM), Figure 5, Figure S3 (bootstrap raw NLP − Labs), Figure S4 (OvO vs DyAM scatter)."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.metrics import roc_auc_score

from panel_label import heading, use_serif, AXIS_PT, TICK_PT, TITLE_PT
use_serif(plt)
KM_SCALE = 0.63   # Figure 6: 2 x 2 composite 6.3 in wide -> each 5 in panel printed at 3.15 in
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "experiments", "results")
SG = os.path.join(RES, "ref", "single")
FIG, SUPP = os.path.join(HERE, "figures"), os.path.join(HERE, "supplementary", "figures")
CLIN = os.path.join(os.path.dirname(HERE), "datasets",
                    "18193MSKMINDProjectM-OmnibusInventory_DATA_2021-12-20_1540-WITH-TB-and-SCANNER.csv")
clin = pd.read_csv(CLIN).drop_duplicates("dmp_pt_id").set_index("dmp_pt_id")
S = json.load(open(os.path.join(SG, "single_partition.json"), encoding="utf-8"))["clinical_variants"]
TD = json.load(open(os.path.join(SG, "tdauc_single.json"), encoding="utf-8"))
BS = json.load(open(os.path.join(SG, "bm1_survival_single.json"), encoding="utf-8"))
BT = json.load(open(os.path.join(SG, "tdauc_bm1_single.json"), encoding="utf-8"))
BM1N = {"dyam": "DyAM", "ovo": "OvO", "dyam_nlp": "DyAM+NLP", "ovo_nlp": "OvO+NLP"}
STEM = {"No clinical": "no_clinical", "+ Labs": "labs", "+ NLP raw": "nlp_raw", "+ NLP-PCA16": "nlppca16"}


def km_panel(fname, arm, variant, title, outdir=None):
    stem = f"21__{variant}"
    sc = pd.read_csv(os.path.join(SG, "scores", f"{stem}.csv"), index_col=0)
    c = clin.reindex(sc.index)
    s = sc["score"]
    hi = (s > s.median()).values
    t, e = c["pfs"].astype(float).values, c["pfs_censor"].astype(int).values
    r = logrank_test(t[hi], t[~hi], event_observed_A=e[hi], event_observed_B=e[~hi])
    big = outdir is None          # main-text Figure 5 panels are shown small in a 2x2 composite -> larger fonts
    fs = dict(title=TITLE_PT / KM_SCALE, chi=TICK_PT / KM_SCALE, leg=TICK_PT / KM_SCALE, tab=TICK_PT / KM_SCALE, lab=AXIS_PT / KM_SCALE, tick=TICK_PT / KM_SCALE) if big else dict(title=10, chi=9, leg=8, tab=7, lab=10, tick=10)
    fig, ax = plt.subplots(figsize=(5, 5.2))
    for m, lab, col in ((~hi, "Low risk", "#3182bd"), (hi, "High risk", "#de2d26")):
        KaplanMeierFitter().fit(t[m], e[m], label=lab).plot_survival_function(ax=ax, color=col, ci_show=True)
    ax.set_xlim(0, 24); ax.set_ylim(0, 1.0); ax.set_xlabel("Time (months)", fontsize=fs["lab"]); ax.set_ylabel("PFS probability", fontsize=fs["lab"])
    ax.tick_params(labelsize=fs["tick"])
    if big and title.startswith("("):
        heading(ax, 0.0, 1.03, title[1], title[4:], scale=KM_SCALE, transform=ax.transAxes)
    else:
        ax.set_title(title, fontsize=fs["title"], fontweight="bold", fontfamily="serif", loc="left")
    ax.text(0.95, 0.92, rf"log-rank $\chi^2={r.test_statistic:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=fs["chi"],
            bbox=dict(boxstyle="round", fc="white", ec="grey", alpha=0.8))
    ax.legend(fontsize=fs["leg"], loc="upper right", bbox_to_anchor=(0.98, 0.80)) if big else ax.legend(fontsize=fs["leg"], loc="lower left")
    tp = [0, 6, 12, 18, 24]
    cells = [[str(int((t[~hi] >= x).sum())) for x in tp], [str(int((t[hi] >= x).sum())) for x in tp]]
    tb = ax.table(cellText=cells, rowLabels=["Low risk", "High risk"], colLabels=[str(x) for x in tp], cellLoc="center", bbox=[0.0, -0.42, 1.0, 0.18])
    tb.auto_set_font_size(False); tb.set_fontsize(fs["tab"])
    fig.subplots_adjust(bottom=0.32, left=0.25 if big else 0.125); fig.savefig(os.path.join(outdir or FIG, fname)); plt.close(fig)
    print(fname, f"chi2={r.test_statistic:.2f}")


SG = os.path.join(RES, "ref", "single21")      # scores of the 21 configurations
for f, v, ti in (("fig_km_cfg21_dyam.pdf", "dyam", "(A) DyAM"), ("fig_km_cfg21_ovo.pdf", "ovo", "(B) DyAM-OvO"),
                 ("fig_km_cfg21_dyam_nlp.pdf", "dyam_nlp", "(C) DyAM-NLP"), ("fig_km_cfg21_ovo_nlp.pdf", "ovo_nlp", "(D) NOAM")):
    km_panel(f, "CFG21", v, ti)
