"""
Fig 1 (DEMO STYLE) — Study overview redrawn in the schematic style of
images/demo-image.png (dashed panels (a)/(b)/(c), heavy black arrows, data
rendered as heatmap/matrix grids, white op-boxes with thin black borders,
coloured node graphs inside a dashed group box; structure is black/white,
colour is reserved for data tokens).  Larger fonts, no overlapping elements.

This does NOT overwrite the original generate_fig1.py / fig1_overview.pdf.
Run from: paper_1seed/  directory
Output:   paper/figures/fig1_overview_v2.pdf  (+ .png preview)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'dejavuserif'
from matplotlib.patches import (FancyBboxPatch, Circle, Ellipse, Polygon,
                                Rectangle)
import numpy as np

np.random.seed(7)

BLACK = '#111111'
GRAY = '#5D6D7E'
LGRAY = '#95A5A6'
from panel_label import heading
PRINT_SCALE = 0.571   # 6.0 in in the manuscript / saved width (audit_fig_fonts.py)
FS = 1.9    # global font-scale factor (point size of every label)

C = dict(clin='#B7460A', gen='#6C3483', rad='#1A73B5', rad2='#2E9ED6',
         path='#1E8449', path2='#27AE60')

# Smaller physical canvas (aspect preserved so circles stay round).  Because the
# figure is placed at width=\textwidth in the paper, a smaller canvas is scaled
# UP less aggressively -> the drawn text renders larger on the printed page.
# (paper textwidth = 394.4pt; at this canvas width the on-page body-text-sized
# labels land close to the 10pt body font instead of ~4-6pt as before.)
# NOTE: figure WIDTH (and xlim) controls the on-page font size once placed at
# width=\textwidth; figure HEIGHT does not.  So the panels were made TALLER
# (more ylim, more figsize height) to give every row/box more breathing room,
# without shrinking the text.
fig = plt.figure(figsize=(10.5, 6.911))
fig.patch.set_facecolor('white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 19)
ax.set_ylim(0, 12.5)
ax.axis('off')


# ── demo-style primitives ────────────────────────────────────────────────────
def dashed_panel(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02',
        facecolor='white', edgecolor=BLACK, linewidth=1.7,
        linestyle=(0, (6, 4)), zorder=1))
    letter, name = title[1], title[4:]          # '(A) Data sources' -> 'A', 'Data sources'
    heading(ax, x + w / 2, y + h + 0.24, letter, name, scale=PRINT_SCALE, ha='center')


def opbox(x, y, w, h, label, fs=9.5, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.03',
        facecolor='white', edgecolor=BLACK, linewidth=lw, zorder=5))
    if label:
        ax.text(x + w / 2, y + h / 2, label, fontsize=fs * FS, color=BLACK,
                ha='center', va='center', zorder=8)


def barrow(x1, y1, x2, y2, conn=None, lw=2.8, ms=24, color=BLACK):
    props = dict(arrowstyle='-|>', color=color, lw=lw, mutation_scale=ms,
                 shrinkA=0, shrinkB=0)
    if conn:
        props['connectionstyle'] = conn
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=props, zorder=7)


def txt(x, y, s, fs=9, color=BLACK, ha='center', va='center', z=8, **kw):
    return ax.text(x, y, s, fontsize=fs * FS, color=color, ha=ha, va=va,
                   zorder=z, **kw)


def heat(x, y, nrow, ncol, cell, cmap, seed, ec_out=BLACK, lw_out=1.5):
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((nrow, ncol))
    cm = plt.get_cmap(cmap)
    lo, hi = d.min(), d.max()
    for i in range(nrow):
        for j in range(ncol):
            t = (d[i, j] - lo) / (hi - lo + 1e-9)
            ax.add_patch(Rectangle((x + j * cell, y + (nrow - 1 - i) * cell),
                cell, cell, fc=cm(t), ec='white', lw=0.5, zorder=5))
    ax.add_patch(Rectangle((x, y), ncol * cell, nrow * cell, fc='none',
                 ec=ec_out, lw=lw_out, zorder=6))
    return ncol * cell, nrow * cell


def array_bar(x, y, n, cell_w, cell_h, cmap, seed, ec_out=BLACK, lw_out=1.4):
    """A single-row feature ARRAY (1-D vector), not a 2-D matrix -- vertically
    centred on y so it lines up with the icon on its left."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n)
    cm = plt.get_cmap(cmap)
    lo, hi = v.min(), v.max()
    y0 = y - cell_h / 2
    for i in range(n):
        t = (v[i] - lo) / (hi - lo + 1e-9)
        ax.add_patch(Rectangle((x + i * cell_w, y0), cell_w, cell_h,
            fc=cm(t), ec='white', lw=0.6, zorder=5))
    ax.add_patch(Rectangle((x, y0), n * cell_w, cell_h, fc='none',
                 ec=ec_out, lw=lw_out, zorder=6))
    return n * cell_w, cell_h


# icons (compact, black/white with a colour accent)
def ico_people(cx, cy, col):
    for k, dx in enumerate((-0.32, 0, 0.32)):
        c = col if k != 1 else LGRAY
        ax.add_patch(Circle((cx + dx, cy + 0.18), 0.10, fc=c, ec='none', zorder=6))
        ax.add_patch(Polygon([(cx + dx - 0.15, cy - 0.22), (cx + dx + 0.15, cy - 0.22),
                     (cx + dx + 0.11, cy + 0.07), (cx + dx - 0.11, cy + 0.07)],
                     closed=True, fc=c, ec='none', zorder=6))


def ico_dna(cx, cy, col):
    t = np.linspace(0, 3.4 * np.pi, 90)
    yy = cy + (t / (3.4 * np.pi) - 0.5) * 1.0
    xa = cx + 0.18 * np.sin(t)
    xb = cx - 0.18 * np.sin(t)
    for i in range(0, len(t), 9):
        ax.plot([xa[i], xb[i]], [yy[i], yy[i]], color='#C9C9C9', lw=1.0, zorder=5)
    ax.plot(xa, yy, color=col, lw=2.2, zorder=6)
    ax.plot(xb, yy, color='#9B59B6', lw=2.2, zorder=6)


def ico_ct(cx, cy, lc):
    w, h = 0.74, 0.74
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
        boxstyle='round,pad=0.01', fc='#15202B', ec=GRAY, lw=1.0, zorder=5))
    ax.add_patch(Ellipse((cx - 0.15, cy), 0.27, 0.47, fc='#34404A', ec='none', zorder=6))
    ax.add_patch(Ellipse((cx + 0.15, cy), 0.27, 0.47, fc='#34404A', ec='none', zorder=6))
    ax.add_patch(Ellipse((cx + 0.13, cy + 0.05), 0.12, 0.15, fc=lc, ec='white',
                 lw=0.7, zorder=7))


def ico_tissue(cx, cy):
    ax.add_patch(FancyBboxPatch((cx - 0.40, cy - 0.38), 0.80, 0.76,
        boxstyle='round,pad=0.02', fc='#FBF5EF', ec='#B9A78F', lw=1.0, zorder=5))
    cols = ['#C8924B', '#B97A36', '#D8B07A', '#A8631F', '#CBA06B']
    for i in range(7):
        bx = cx + np.random.uniform(-0.27, 0.27)
        by = cy + np.random.uniform(-0.25, 0.25)
        ax.add_patch(Ellipse((bx, by), np.random.uniform(0.13, 0.24),
                     np.random.uniform(0.13, 0.24), angle=np.random.uniform(0, 180),
                     fc=cols[i % len(cols)], ec='none', alpha=0.85, zorder=6))


# ═════════════════════════════════════════════════════════════════════════════
# PANEL (a) — Multimodal data sources (five groups here; two radiology/pathology
# arms and per-site lesions give the six sources and up to seven model inputs)
# ═════════════════════════════════════════════════════════════════════════════
AX, AY, AW, AH = 0.35, 0.55, 6.35, 11.0
dashed_panel(AX, AY, AW, AH, '(A) Data sources')


def elbow(points, color=BLACK, lw=2.0, ms=15):
    # polyline with right angles only; the arrow head sits on the last segment
    for (x1, y1), (x2, y2) in zip(points[:-2], points[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, zorder=6,
                solid_capstyle='round')
    barrow(*points[-2], *points[-1], lw=lw, ms=ms, color=color)


mods = [
    ('clin', 'Clinical data', 'people', 'YlOrBr', 7, 'numbers or\nembedding', 11),
    ('gen', 'Genomics (MSK-IMPACT)', 'dna', 'Purples', 8, 'feature\narray', 21),
    ('rad', 'CT radiomics: PC, PL, LN', 'ct', 'Blues', 8, 'feature\narray', 31),
    ('path', 'Pathology: IHC-A or IHC-G', 'tissue', 'Greens', 8, 'feature\narray', 41),
    ('tps', 'PD-L1 TPS', 'tps', 'Greens', 1, 'a single value\n(0–100%)', 51),
]
C['tps'] = '#0E6655'
row_y = [9.15, 7.12, 5.09, 3.06, 1.03]
ICON_BOX = 0.94
for (key, title, icon, cmap, ncell, note, seed), ry in zip(mods, row_y):
    col = C[key]
    cy = ry + 0.55
    txt(AX + 0.30, ry + 1.28, title, fs=7.3, color=col, ha='left',
        fontweight='bold')
    icx = AX + 0.82
    ax.add_patch(FancyBboxPatch((icx - ICON_BOX / 2, cy - ICON_BOX / 2),
        ICON_BOX, ICON_BOX, boxstyle='round,pad=0.02', facecolor='#F4F5F6',
        edgecolor='#D5D8DC', linewidth=1.0, zorder=4))
    if icon == 'people':
        ico_people(icx, cy, col)
    elif icon == 'dna':
        ico_dna(icx, cy, col)
    elif icon == 'ct':
        ico_ct(icx, cy, '#E74C3C')
    elif icon == 'tissue':
        ico_tissue(icx, cy)
    else:
        txt(icx, cy, '%', fs=12, color=col, fontweight='bold')
    barrow(AX + 1.42, cy, AX + 1.94, cy, lw=2.0, ms=15)
    mx = AX + 2.10
    if ncell == 1:   # PD-L1 TPS is one number: a filled square with its label next to it
        ax.add_patch(Rectangle((mx, cy - 0.27), 0.54, 0.54, fc=C['tps'], ec=BLACK,
                     lw=1.4, zorder=5))
        txt(mx + 0.54 + 0.24, cy, note, fs=6.8, color=GRAY, ha='left')
    else:
        array_bar(mx, cy, ncell, 0.28, 0.54, cmap, seed=seed)
        txt(mx + ncell * 0.28 + 0.20, cy, note, fs=6.8, color=GRAY, ha='left')

txt(AX + AW / 2, AY + 0.22, 'per-modality feature blocks', fs=7.4, color=GRAY,
    style='italic')

# ═════════════════════════════════════════════════════════════════════════════
# PANEL (b) — DyAM attention fusion: a risk branch and an attention branch
# ═════════════════════════════════════════════════════════════════════════════
BX, BY, BW, BH = 7.25, 0.55, 6.85, 11.0
dashed_panel(BX, BY, BW, BH, '(B) Proposed model: NOAM')

# model inputs: one lesion site each for CT, one pathology arm at a time
MODS7 = [('CT · PC', C['rad']), ('CT · PL', C['rad']), ('CT · LN', C['rad']),
         ('IHC-A / G', C['path']), ('PD-L1 TPS', C['tps']),
         ('Genomics', C['gen']), ('Clinical', C['clin'])]
gx, gw = BX + 0.18, 2.45
node_x = gx + gw - 0.34
ytop, ybot = BY + BH - 1.55, BY + 3.05
ny = np.linspace(ytop, ybot, len(MODS7))
gy0, gy1 = ybot - 0.50, ytop + 0.50
ax.add_patch(FancyBboxPatch((gx, gy0), gw, gy1 - gy0,
    boxstyle='round,pad=0.03', facecolor='white', edgecolor=GRAY, linewidth=1.4,
    linestyle=(0, (4, 3)), zorder=3))
txt(gx + gw / 2, gy1 + 0.34, 'up to 7 inputs', fs=6.2, color=GRAY, style='italic')
for yy, (lab, col) in zip(ny, MODS7):
    txt(gx + 0.14, yy, lab, fs=5.6, color=BLACK, ha='left')
    ax.add_patch(Circle((node_x, yy), 0.18, fc=col, ec=BLACK, lw=1.1, zorder=6))

mx0, mw = BX + 3.20, 2.90
mxc = mx0 + mw / 2
RISK_Y, ATT_Y = 9.35, 6.50

# risk branch
opbox(mx0, RISK_Y - 0.85, mw, 1.70, '', lw=1.5)
txt(mxc, RISK_Y + 0.42, 'Risk scores', fs=6.0, fontweight='bold')
txt(mxc, RISK_Y - 0.30, r'$r_i=\tanh(\cdot)$', fs=6.6)

# attention branch
opbox(mx0, ATT_Y - 1.30, mw, 2.60, '', lw=1.5)
txt(mxc, ATT_Y + 0.94, 'Attention weights', fs=6.0, fontweight='bold')
heat(mxc - 0.46, ATT_Y - 0.34, 1, 5, 0.185, 'Greys', seed=42)
txt(mxc, ATT_Y + 0.22, r'$a_i$  (sum to 1)', fs=6.0, color=GRAY)
txt(mxc, ATT_Y - 0.88, 'cooperative or OvO', fs=5.8, color=BLACK, style='italic')

# inputs -> both branches: one straight arrow each
barrow(gx + gw + 0.07, RISK_Y, mx0 - 0.06, RISK_Y, lw=2.2, ms=17)
barrow(gx + gw + 0.07, ATT_Y, mx0 - 0.06, ATT_Y, lw=2.2, ms=17)

# fusion node: attention enters from above, risk scores come round on the right
SUM_Y = 3.85
ax.add_patch(Circle((mxc, SUM_Y), 0.55, fc=BLACK, ec='white', lw=1.5, zorder=7))
txt(mxc, SUM_Y, r'$\Sigma$', fs=10, color='white')
barrow(mxc, ATT_Y - 1.35, mxc, SUM_Y + 0.58, lw=2.2, ms=17)
RAIL = mx0 + mw + 0.38
elbow([(mx0 + mw + 0.05, RISK_Y), (RAIL, RISK_Y), (RAIL, SUM_Y),
       (mxc + 0.58, SUM_Y)], lw=2.2, ms=17)

# output
barrow(mxc, SUM_Y - 0.58, mxc, 2.52, lw=2.2, ms=17)
opbox(mxc - 1.55, 1.62, 3.10, 0.82, r'$\hat{y}=\sum_i r_i a_i$', fs=7.0)
txt(mxc, 1.22, 'response: PR/CR vs SD/PD', fs=5.8, color=BLACK)

txt(BX + BW / 2, BY + 0.20, 'a missing source is masked (zero weight)',
    fs=5.8, color=GRAY, style='italic')

# ═════════════════════════════════════════════════════════════════════════════
# PANEL (c) — Evaluation: parallel analyses of one score per patient
# ═════════════════════════════════════════════════════════════════════════════
CX, CY, CW, CH = 14.65, 0.55, 4.0, 11.0
dashed_panel(CX, CY, CW, CH, '(C) Evaluation')

TRUNK = CX + 0.34
DX, DW = CX + 0.92, 2.55
txt(CX + CW / 2, CY + CH - 0.62, 'one risk score\nper patient', fs=7.4,
    fontweight='bold')
VEC_Y = CY + CH - 1.62
heat(CX + CW / 2 - 0.88, VEC_Y - 0.14, 1, 8, 0.22, 'Greys', seed=3)


def mini_roc(cx, cy, w, h):
    ax.add_patch(Rectangle((cx, cy), w, h, fc='white', ec=BLACK, lw=1.2, zorder=5))
    ax.plot([cx, cx + w], [cy, cy + h], color=LGRAY, lw=0.9, ls='--', zorder=6)
    xs = np.linspace(0, 1, 40)
    ax.plot(cx + xs * w, cy + xs ** 0.32 * h, color=C['rad'], lw=2.4, zorder=7)


def mini_km(cx, cy, w, h):
    # schematic step curves (not data)
    ax.add_patch(Rectangle((cx, cy), w, h, fc='white', ec=BLACK, lw=1.2, zorder=5))
    t = np.array([0, .12, .24, .38, .52, .68, .84, 1.0])
    for surv, col in ((np.array([1, .93, .84, .74, .66, .58, .52, .52]), C['rad']),
                      (np.array([1, .74, .55, .41, .30, .22, .15, .15]), C['clin'])):
        ax.step(cx + t * w, cy + 0.04 * h + 0.92 * h * surv, where='post',
                color=col, lw=2.0, zorder=7)


def mini_forest(cx, cy, w, h):
    ax.add_patch(Rectangle((cx, cy), w, h, fc='white', ec=BLACK, lw=1.2, zorder=5))
    ax.plot([cx + 0.30 * w, cx + 0.30 * w], [cy, cy + h], color=LGRAY, lw=0.9,
            ls='--', zorder=6)
    for k, yy in enumerate(np.linspace(cy + 0.22 * h, cy + 0.80 * h, 3)):
        x0 = cx + 0.35 * w + 0.05 * k * w
        ax.plot([x0, x0 + 0.40 * w], [yy, yy], color=C['path'], lw=2.0, zorder=7)
        ax.plot(x0 + 0.18 * w, yy, 'o', color=C['path'], ms=5,
                markeredgecolor='black', zorder=8)


# (title, drawing, y of the title centre, y of the branch arrow)
blocks = [('Response: AUC', mini_roc, 8.85, 7.80),
          ('PFS: Kaplan–Meier,\nlog-rank', mini_km, 6.55, 5.35),
          ('PFS: Cox\nhazard ratio', mini_forest, 4.10, 2.90)]
for title, draw, ty, yb in blocks:
    txt(DX + DW / 2, ty, title, fs=6.4, fontweight='bold')
    draw(DX, yb - 0.62, DW, 1.24)
    barrow(TRUNK, yb, DX - 0.05, yb, lw=1.8, ms=13)
LAST_Y = 1.28
txt(DX + DW / 2, LAST_Y, 'PFS: C-index,\ntime-dependent\nAUC', fs=6.4, fontweight='bold')
ARROW_Y = LAST_Y + 0.34   # arrow points at the first line, clear of 'time-dependent'
barrow(TRUNK, ARROW_Y, DX - 0.05, ARROW_Y, lw=1.8, ms=13)
# trunk: leaves the score vector and feeds every analysis
ax.plot([CX + CW / 2 - 0.94, TRUNK, TRUNK], [VEC_Y - 0.03, VEC_Y - 0.03, ARROW_Y],
        color=BLACK, lw=1.8, zorder=6, solid_capstyle='round',
        solid_joinstyle='round')

# ── inter-panel heavy arrows ─────────────────────────────────────────────────
barrow(AX + AW + 0.05, AY + AH / 2, BX - 0.05, AY + AH / 2, lw=3.2, ms=28)
barrow(BX + BW + 0.05, BY + BH / 2, CX - 0.05, BY + BH / 2, lw=3.2, ms=28)

plt.savefig('figures/fig1_overview_v2.pdf', dpi=300, bbox_inches='tight',
            facecolor='white')
plt.savefig('figures/fig1_overview_v2.png', dpi=170, bbox_inches='tight',
            facecolor='white')
print('Saved: figures/fig1_overview_v2.pdf  +  .png')
