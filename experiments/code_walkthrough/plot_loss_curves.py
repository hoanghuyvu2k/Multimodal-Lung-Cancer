"""Loss curves (mean +- SD over the 10 folds) from experiments/results/ref/code_walkthrough/code_slides_data.json.

Usage, from the repository root:  python experiments/code_walkthrough/plot_loss_curves.py <out.png> [--vi]
--vi writes the Vietnamese labels used on the slides. The figure is 672 pt wide, the width at which it is inserted
on the slides, so its 20 pt text is 20 pt on the slide.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt

CODE = Path(__file__).resolve().parents[2]
d = json.load(open(CODE / "experiments/results/ref/code_walkthrough/code_slides_data.json", encoding="utf-8"))
out = Path(sys.argv[1])
VI = "--vi" in sys.argv
T = ({"noam": "NOAM, cấu hình 21", "dyam": "DyAM, cấu hình 17", "train": "huấn luyện", "test": "fold kiểm tra"} if VI else
     {"noam": "NOAM, configuration 21", "dyam": "DyAM, configuration 17", "train": "training", "test": "held-out fold"})
plt.rcParams.update({"font.size": 20, "axes.titlesize": 20, "axes.labelsize": 20, "xtick.labelsize": 20,
                     "ytick.labelsize": 20, "legend.fontsize": 20})
fig, axes = plt.subplots(1, 2, figsize=(672 / 72, 3.8), sharey=True)
for ax, (key, title) in zip(axes, [("noam_cfg21", T["noam"]), ("dyam_cfg17", T["dyam"])]):
    r = d["runs"][key]
    for name, lab, col in (("train_bce", T["train"], "#c00000"), ("heldout_bce", T["test"], "#1f4e79")):
        a = np.array([c[name] for c in r["curves"]]); m, s = a.mean(0), a.std(0); x = np.arange(len(m))
        ax.plot(x, m, color=col, lw=2.5, label=lab); ax.fill_between(x, m - s, m + s, color=col, alpha=0.15)
    ax.set_title(title); ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.set_xlim(0, 125); ax.set_xticks([0, 40, 80, 120])
axes[0].set_ylabel("BCE")
if VI:
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
axes[0].legend(loc="upper right", frameon=False, handlelength=1.2)
fig.tight_layout(); fig.savefig(out, dpi=200); print("wrote", out)
