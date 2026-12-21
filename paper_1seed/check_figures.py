# -*- coding: utf-8 -*-
"""Automatic layout check for the schematic figures of the paper.

Run:  python paper_1seed/check_figures.py        (from paper/ or code/)

Catches 3 kinds of error that are easy to miss by eye:
  1. TEXT-OVERLAP : two labels overlap.
  2. BOX-OVERFLOW : a label sticks out of the box that contains it.
  3. FIG-OVERFLOW : a label sticks out of the figure area.

How it works: exec the figure script (with savefig removed), then measure
the real get_window_extent() of every text artist after rendering, not an
estimate from the number of characters.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

# The Windows console defaults to cp1252 and breaks on non-ASCII labels.
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

HERE = Path(__file__).resolve().parent

FIG_SCRIPTS = [
    ('Figure 1  (study overview)',       'generate_fig1_demo.py'),
    ('Figure 2  (NLP pipeline)',         'generate_fig2_raw_demo.py'),
    ('Figure 3  (attention architect.)', 'generate_fig_attention_demo.py'),
]
sys.path.insert(0, str(HERE))   # panel_label.py

# Overlaps below this threshold are ignored (unit: overlap area as a fraction
# of the smaller label).
OVERLAP_TOL = 0.08
EDGE_TOL = 0.04          # edge tolerance, data units


def load_axes(script_path):
    """Exec the figure script and return (fig, ax, tight), skipping savefig.

    `tight` = whether the script saves with bbox_inches='tight'. If it does,
    text outside xlim/ylim is STILL fully shown (the canvas grows on save), so
    it must not be counted as an overflow.
    """
    src = script_path.read_text(encoding='utf-8')
    tight = "bbox_inches='tight'" in src or 'bbox_inches="tight"' in src
    if 'plt.savefig' in src:
        src = src[:src.index('plt.savefig')]
    g = {'__name__': '__main__', '__file__': str(script_path)}
    exec(compile(src, script_path.name, 'exec'), g)
    fig, ax = g['fig'], g['ax']
    fig.canvas.draw()
    return fig, ax, tight


def bbox_of(artist, ax, renderer):
    return artist.get_window_extent(renderer=renderer).transformed(
        ax.transData.inverted())


def inter_area(a, b):
    dx = min(a.x1, b.x1) - max(a.x0, b.x0)
    dy = min(a.y1, b.y1) - max(a.y0, b.y0)
    return dx * dy if (dx > 0 and dy > 0) else 0.0


def check(script_name):
    path = HERE / script_name
    fig, ax, tight = load_axes(path)
    r = fig.canvas.get_renderer()

    texts = [t for t in ax.texts if t.get_text().strip()]
    tb = [bbox_of(t, ax, r) for t in texts]

    problems = []

    # ── 1. text overlapping text ─────────────────────────────────────────
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            ov = inter_area(tb[i], tb[j])
            if ov <= 0:
                continue
            small = min(tb[i].width * tb[i].height, tb[j].width * tb[j].height)
            frac = ov / small if small else 0
            if frac > OVERLAP_TOL:
                problems.append(
                    ('TEXT-OVERLAP',
                     f'{texts[i].get_text()[:28]!r} <-> '
                     f'{texts[j].get_text()[:28]!r}  (overlap {frac:.0%})'))

    # ── 2. text overflowing its box ──────────────────────────────────────
    boxes = []
    for p in ax.patches:
        if type(p).__name__ not in ('FancyBboxPatch', 'Rectangle'):
            continue
        bb = bbox_of(p, ax, r)
        if bb.width < 0.4 or bb.height < 0.2:      # skip tiny heatmap cells
            continue
        boxes.append(bb)

    x0f, x1f = ax.get_xlim()
    y0f, y1f = ax.get_ylim()
    fig_w = x1f - x0f

    for t, b in zip(texts, tb):
        cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        cont = [bb for bb in boxes
                if bb.x0 <= cx <= bb.x1 and bb.y0 <= cy <= bb.y1]
        if not cont:
            continue
        host = min(cont, key=lambda bb: bb.width * bb.height)
        if host.width > 0.85 * fig_w:              # outer panel -> skip
            continue
        over_r = b.x1 - host.x1
        over_l = host.x0 - b.x0
        if over_r > EDGE_TOL or over_l > EDGE_TOL:
            problems.append(
                ('BOX-OVERFLOW',
                 f'{t.get_text()[:34]!r}  over right {over_r:+.2f} / '
                 f'over left {over_l:+.2f} units'))

    # ── 3. text overflowing the figure area ──────────────────────────────
    # Only meaningful when NOT saving with bbox_inches='tight'; with 'tight'
    # matplotlib grows the canvas on save, so text outside xlim/ylim is still shown.
    if not tight:
        for t, b in zip(texts, tb):
            if (b.x0 < x0f - EDGE_TOL or b.x1 > x1f + EDGE_TOL
                    or b.y0 < y0f - EDGE_TOL or b.y1 > y1f + EDGE_TOL):
                problems.append(
                    ('FIG-OVERFLOW',
                     f'{t.get_text()[:34]!r} outside the figure area'))

    matplotlib.pyplot.close(fig)
    return len(texts), problems


def main():
    total = 0
    for title, script in FIG_SCRIPTS:
        n_text, problems = check(script)
        status = 'OK' if not problems else f'{len(problems)} ERRORS'
        print(f'\n{title:<34} [{n_text} labels]  -> {status}')
        for kind, msg in problems:
            print(f'    {kind:<14} {msg}')
        total += len(problems)

    print(f'\n{"=" * 62}\nTOTAL: {total} layout errors')
    return 1 if total else 0


if __name__ == '__main__':
    sys.exit(main())
