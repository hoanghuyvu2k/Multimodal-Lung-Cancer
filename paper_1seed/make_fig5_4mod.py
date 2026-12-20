"""Figure 5 of the main text: survival association of the four models in the two configurations with all four data modalities (20, 21).
One figure with three panels (A, B, C) and the legend in the fourth cell of a 2 x 2 grid.
Reads the same JSON as make_figs_single.py (experiments/results/ref/single21); the 21-configuration version of the figure is in the supplementary (Figure S7).
Output: figures/fig5_survival_4mod.pdf     Run from paper_1seed/:  python make_fig5_4mod.py"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from panel_label import heading, use_serif, AXIS_PT, TICK_PT
use_serif(plt)
PRINT_SCALE = 0.714   # 5.0 in in the manuscript / 7.0 in
AX_FS, TK_FS = AXIS_PT / PRINT_SCALE, TICK_PT / PRINT_SCALE

HERE = os.path.dirname(os.path.abspath(__file__))
D21 = os.path.join(os.path.dirname(HERE), "experiments", "results", "ref", "single21")
FIG = os.path.join(HERE, "figures")
S21 = {}
for f in glob.glob(os.path.join(D21, "surv_part*.json")):
    S21.update(json.load(open(f, encoding="utf-8")))
T21 = json.load(open(os.path.join(D21, "tdauc_21.json"), encoding="utf-8"))
cfg = [v for _, v in sorted(S21.items(), key=lambda kv: kv[1]["idx"]) if v["idx"] in (20, 21)]
ARM = {20: "IHC-A", 21: "IHC-G"}
MODELS = (("dyam", "DyAM", "#4393c3"), ("ovo", "DyAM-OvO", "#d6604d"), ("dyam_nlp", "DyAM-NLP", "#92c5de"),
          ("ovo_nlp", "NOAM", "#f4a582"))
xx = np.arange(len(cfg))
W = 0.2

PANELS = (("A", lambda v, m: T21[f"{v['idx']:02d}__{m}"]["12"], "Time-dependent AUC\n(12 months)", (0.5, 0.8), 0.5),
          ("B", lambda v, m: v[m]["cox_hr"], "Cox hazard ratio\nper unit risk score", (0, 8), 1),
          ("C", lambda v, m: v[m]["km_chi2"], r"Log-rank $\chi^2$", (0, 28), 3.84))

fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.0))
handles = []
for ax, (letter, getter, ylabel, ylim, hline) in zip(axes.flat, PANELS):
    for j, (m, lab, col) in enumerate(MODELS):
        h = ax.bar(xx + (j - 1.5) * W, [getter(v, m) for v in cfg], W, label=lab, color=col, edgecolor="black", linewidth=0.5)
        if letter == "A":
            handles.append(h)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"Config. {v['idx']}\n({ARM[v['idx']]})" for v in cfg], fontsize=TK_FS)
    ax.set_ylabel(ylabel, fontsize=AX_FS)
    ax.set_ylim(*ylim)
    ax.axhline(hline, ls="--", color="grey", lw=1)
    ax.tick_params(axis="y", labelsize=TK_FS)
    heading(ax, 0.0, 1.05, letter, scale=PRINT_SCALE, transform=ax.transAxes)     # panel letter above the axes, outside the plot
ax = axes.flat[3]
ax.axis("off")
ax.legend(handles, [m[1] for m in MODELS], loc="center", fontsize=TK_FS, frameon=False, handlelength=1.6, labelspacing=1.1)
fig.tight_layout(h_pad=2.2, w_pad=2.2)
fig.savefig(os.path.join(FIG, "fig5_survival_4mod.pdf"))
plt.close(fig)
print("Figure 5 (four-modality configurations) done")
