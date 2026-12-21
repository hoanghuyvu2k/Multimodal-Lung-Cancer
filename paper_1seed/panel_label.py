"""Shared convention for the panel labels of every figure in the paper (paper_1seed).
The label "(A)" is DejaVu Serif bold 11 pt WHEN PRINTED; the panel title (if any) is bold 9.5 pt when printed, on the same line, after the label.
`scale` = printed width / saved figure width (see audit_fig_fonts.py); size in the script = printed size / scale.
Other printed font sizes: axis titles 8.5 pt, tick labels / legends / text inside the figure 7.5 pt."""
LABEL_PT, TITLE_PT, AXIS_PT, TICK_PT = 11.0, 9.5, 8.5, 7.5
FONT = dict(family="serif")


def use_serif(plt):
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "dejavuserif"


def heading(ax, x, y, letter, title=None, scale=1.0, ha="left", transform=None, gap_pt=5.0, zorder=10, color="#111111"):
    """Draw '(letter)' + title on the same baseline at (x, y). ha='left': starts at x; ha='center': the whole group is centred at x."""
    tr = transform or ax.transData
    fig = ax.figure
    kw = dict(fontweight="bold", va="bottom", ha="left", transform=tr, zorder=zorder, color=color, clip_on=False, **FONT)
    lab = ax.text(x, y, f"({letter})", fontsize=LABEL_PT / scale, **kw)
    if not title:
        texts = [lab]
    else:
        # the title is anchored to the right edge of the label, computed at draw time -> correct spacing at any dpi / format
        tt = ax.annotate(title, xy=(1, 0), xycoords=lab, xytext=(gap_pt / scale, 0), textcoords="offset points",
                         fontsize=TITLE_PT / scale, fontweight="bold", va="bottom", ha="left", zorder=zorder,
                         color=color, annotation_clip=False, **FONT)
        texts = [lab, tt]
    if ha == "center":
        r = fig.canvas.get_renderer()
        bb = [t.get_window_extent(r) for t in texts]
        half = (bb[-1].x1 - bb[0].x0) / 2.0
        px, py = tr.transform(lab.get_position())
        lab.set_position(tr.inverted().transform((px - half, py)))   # the title follows the label
    return texts
