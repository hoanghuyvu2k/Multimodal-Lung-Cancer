"""Quy ước chung cho nhãn panel của mọi hình trong bài (paper_1seed).
Nhãn "(A)" chữ có chân DejaVu Serif đậm 11 pt KHI IN, tiêu đề panel (nếu có) đậm 9.5 pt khi in, cùng dòng, sau nhãn.
`scale` = bề rộng in / bề rộng hình khi lưu (xem audit_fig_fonts.py); cỡ trong script = cỡ in / scale.
Cỡ chữ khác khi in: tên trục 8.5 pt, số trên trục / chú giải / chữ trong hình 7.5 pt."""
LABEL_PT, TITLE_PT, AXIS_PT, TICK_PT = 11.0, 9.5, 8.5, 7.5
FONT = dict(family="serif")


def use_serif(plt):
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "dejavuserif"


def heading(ax, x, y, letter, title=None, scale=1.0, ha="left", transform=None, gap_pt=5.0, zorder=10, color="#111111"):
    """Vẽ '(letter)' + title trên cùng đường chân chữ tại (x, y). ha='left': bắt đầu tại x; ha='center': cả cụm canh giữa tại x."""
    tr = transform or ax.transData
    fig = ax.figure
    kw = dict(fontweight="bold", va="bottom", ha="left", transform=tr, zorder=zorder, color=color, clip_on=False, **FONT)
    lab = ax.text(x, y, f"({letter})", fontsize=LABEL_PT / scale, **kw)
    if not title:
        texts = [lab]
    else:
        # tiêu đề neo vào mép phải của nhãn, tính lúc vẽ -> khoảng cách đúng ở mọi dpi / định dạng
        tt = ax.annotate(title, xy=(1, 0), xycoords=lab, xytext=(gap_pt / scale, 0), textcoords="offset points",
                         fontsize=TITLE_PT / scale, fontweight="bold", va="bottom", ha="left", zorder=zorder,
                         color=color, annotation_clip=False, **FONT)
        texts = [lab, tt]
    if ha == "center":
        r = fig.canvas.get_renderer()
        bb = [t.get_window_extent(r) for t in texts]
        half = (bb[-1].x1 - bb[0].x0) / 2.0
        px, py = tr.transform(lab.get_position())
        lab.set_position(tr.inverted().transform((px - half, py)))   # tiêu đề đi theo nhãn
    return texts
