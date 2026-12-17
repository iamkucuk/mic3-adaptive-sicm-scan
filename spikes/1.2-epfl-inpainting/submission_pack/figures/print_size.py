"""Print-size check for the summary figures: every visible label must print at >= 7 pt.

The LaTeX summary places each figure at full text width on A4 with 1.8 cm margins (174 mm),
so a figure drawn W inches wide prints at TEXTWIDTH_IN / W of its drawn size.
"""
from matplotlib.text import Text

TEXTWIDTH_IN = (210.0 - 2 * 18.0) / 25.4  # 6.85 in
MIN_PRINT_PT = 7.0


def check_print_size(fig, name: str) -> float:
    """Raise if any visible label prints below MIN_PRINT_PT, runs past the figure edge or overlaps another label or plot area; return the smallest printed size."""
    fig.canvas.draw()
    scale = TEXTWIDTH_IN / fig.get_figwidth()
    sizes = [(t.get_fontsize() * scale, t.get_text()) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    small = [(round(p, 2), s) for p, s in sizes if p < MIN_PRINT_PT - 1e-9]
    if small:
        raise ValueError(f"{name}: {len(small)} labels print below {MIN_PRINT_PT} pt at full text width: {small[:8]}")
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent()) for t in texts]
    fw, fh = fig.bbox.width, fig.bbox.height
    outside = [s for s, b in boxes if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > fw + 0.5 or b.y1 > fh + 0.5]
    if outside:
        raise ValueError(f"{name}: labels run past the figure edge: {outside[:6]}")
    clashes = [(a, c) for i, (a, b1) in enumerate(boxes) for c, b2 in boxes[i + 1:]
               if b1.overlaps(b2) and min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > 1 and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > 1]
    if clashes:
        raise ValueError(f"{name}: {len(clashes)} overlapping label pairs: {clashes[:6]}")
    # a label of one plot must not run into another plot area (for example an x-axis label into a colour bar)
    owner = {id(t): ax for ax in fig.axes for t in ax.findobj(Text)}  # axis labels have t.axes None
    into_axes = []
    for t in texts:
        own = owner.get(id(t))
        if own is None:  # figure-level text (for example a group header drawn over a panel on purpose)
            continue
        b = t.get_window_extent()
        for i, ax in enumerate(fig.axes):
            if ax is not own and ax.get_visible() and ax.axison and \
                    min(b.x1, ax.bbox.x1) - max(b.x0, ax.bbox.x0) > 1 and min(b.y1, ax.bbox.y1) - max(b.y0, ax.bbox.y0) > 1:
                into_axes.append((t.get_text(), i))
    if into_axes:
        raise ValueError(f"{name}: {len(into_axes)} labels run into another plot area: {into_axes[:6]}")
    smallest = min(p for p, _s in sizes)
    print(f"{name}: {len(sizes)} labels, smallest prints at {smallest:.2f} pt at full text width ({TEXTWIDTH_IN:.2f} in)")
    return smallest
