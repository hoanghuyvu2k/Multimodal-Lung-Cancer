"""Figure 4: AUC of the four models in configurations 20 and 21 (13 clinical variables vs clinical embedding).
Single 10-fold partition; bar = pooled out-of-fold AUC, whisker = +-1 SD of the 10 fold AUCs (perfold_stats.json).
Bars are grouped by configuration; each pair shows one attention mechanism with the 13 clinical variables and with the
clinical embedding, and the bracket gives the change of the pooled AUC. Colours as in Figure 5.
Run from paper_1seed/:  python generate_fig_auc_allmod.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from panel_label import AXIS_PT, TICK_PT, use_serif
use_serif(plt)
BLACK = '#111111'
PRINT_SCALE = 1.0     # drawn at its printed size (5.0 in wide in the manuscript)
AX_FS, TK_FS = AXIS_PT / PRINT_SCALE, TICK_PT / PRINT_SCALE
P = json.load(open(Path(__file__).resolve().parents[1] / 'experiments' / 'results' / 'ref' / 'single' / 'perfold_stats.json',
                   encoding='utf-8'))['cfg']
CFGS = [('20', 'Configuration 20 (IHC-A)'), ('21', 'Configuration 21 (IHC-G)')]
# order inside a group: pairs (variables -> embedding) for each attention mechanism; colours as in Figure 5
MODELS = [('dyam', 'DyAM', '#4393c3'), ('dyam_nlp', 'DyAM-NLP', '#92c5de'),
          ('ovo', 'DyAM-OvO', '#d6604d'), ('ovo_nlp', 'NOAM', '#f4a582')]
W, GAP = 0.19, 0.06                                       # bar width, extra gap between the two pairs
OFF = np.array([-1.5 * W - GAP / 2, -0.5 * W - GAP / 2, 0.5 * W + GAP / 2, 1.5 * W + GAP / 2])

fig, ax = plt.subplots(figsize=(5.0, 3.3))
top = {}
for j, (m, lab, col) in enumerate(MODELS):
    for g, (c, _) in enumerate(CFGS):
        v = P[f'{c}__{m}']; a, s = v['pooled'], v['fold_sd']; xi = g + OFF[j]
        ax.bar(xi, a, W, yerr=s, capsize=2.0, color=col, edgecolor=BLACK, linewidth=0.5,
               error_kw=dict(ecolor='#555555', elinewidth=0.7, capthick=0.7), label=lab if g == 0 else None)
        ax.text(xi, a + s + 0.005, f'{a:.3f}', ha='center', va='bottom', fontsize=TK_FS - 0.5)
        top[(g, j)] = (xi, a, a + s)
# brackets: change from the 13 clinical variables to the clinical embedding
for g in range(len(CFGS)):
    for j0 in (0, 2):
        (x0, a0, t0), (x1, a1, t1) = top[(g, j0)], top[(g, j0 + 1)]
        yb = max(t0, t1) + 0.032
        ax.plot([x0, x0, x1, x1], [yb - 0.008, yb, yb, yb - 0.008], color=BLACK, lw=0.7)
        ax.text((x0 + x1) / 2, yb + 0.003, f'{a1 - a0:+.3f}', ha='center', va='bottom', fontsize=TK_FS, fontweight='bold')
ax.axhline(0.80, ls='--', color='#555555', lw=0.8, zorder=0)
ax.text(1.5 + 0.02, 0.80, 'DyAM, original\npublication (0.80)', ha='left', va='center', fontsize=TK_FS - 0.5,
        color='#555555', clip_on=False)
ax.set_xticks(range(len(CFGS)))
ax.set_xticklabels([c[1] for c in CFGS], fontsize=TK_FS)
ax.set_xlim(-0.5, 1.5)
ax.tick_params(axis='y', labelsize=TK_FS)
ax.set_ylim(0.60, 1.0)
ax.set_ylabel('AUC', fontsize=AX_FS)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=TK_FS, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.2,
          columnspacing=1.0)
fig.tight_layout()
fig.savefig('figures/fig_auc_nlpraw_allmod.pdf', bbox_inches='tight')
fig.savefig('figures/fig_auc_nlpraw_allmod.png', dpi=170, bbox_inches='tight')
print('saved figures/fig_auc_nlpraw_allmod')
