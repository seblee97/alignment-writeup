"""Generate the TikZ overlay (arrows + labels) for Fig. 1b on top of presentation_figs/fig1b_raw.pdf.

The raw PDF holds only the icons. This script rasterises it, finds each icon's pixels, and places every arrow so
that the gap between the arrow's base and the source icon, and between its tip and the target icon, is the same
(GAP, in PDF points) everywhere. Names sit NAME_GAP above/below their icon's bounding box.

Usage:  python fig1b_overlay.py <rasterised fig1b_raw.pdf png> > fig1b_overlay.tex
(the PNG must be a render of the PDF's crop box, e.g. `qlmanage -t -s 4000 fig1b_raw.pdf`).
"""
import sys
import numpy as np
from PIL import Image
from scipy import ndimage

CROP_W = 505.345 - 169.0867  # crop-box width of fig1b_raw.pdf in PDF points
GAP = 5.0                     # arrow-to-icon gap at both ends, PDF points
NAME_GAP = 5.0                # icon-to-name gap, PDF points

im = np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(int)
H, W, _ = im.shape
s = W / CROP_W  # pixels per PDF point
lab, n = ndimage.label(im.min(axis=2) < 235)
objs = ndimage.find_objects(lab)

# assign connected components to icons by their bounding-box centre (in crop-relative PDF points)
ICON_BOXES = {  # rough regions, PDF points, (x0, x1, y0, y1) with y measured up from the bottom of the crop
    'helpful': (0, 48, 125, 166), 'harm': (160, 200, 125, 166), 'monitor': (280, 336, 125, 166),
    'brain': (0, 48, 0, 50), 'actor': (162, 205, 0, 40),  # actor box excludes its shield
}
masks = {k: np.zeros((H, W), bool) for k in ICON_BOXES}
for i, sl in enumerate(objs, 1):
    m = lab == i
    if m.sum() < 200:
        continue
    ys, xs = sl
    cx, cy = (xs.start + xs.stop) / 2 / s, (H - (ys.start + ys.stop) / 2) / s
    for k, (x0, x1, y0, y1) in ICON_BOXES.items():
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            masks[k] |= m

# treat each icon as a solid silhouette: close small internal gaps (brain halves, robot ears) and fill holes
CLOSE = int(3 * s)  # ~3 PDF points
for k in masks:
    closed = ndimage.binary_closing(np.pad(masks[k], CLOSE), structure=np.ones((CLOSE, CLOSE)))[CLOSE:-CLOSE, CLOSE:-CLOSE]
    masks[k] = ndimage.binary_fill_holes(closed | masks[k])

def bbox(k):
    ys, xs = np.nonzero(masks[k])
    return xs.min() / s, (xs.max() + 1) / s, (H - ys.max() - 1) / s, (H - ys.min()) / s  # x0, x1, y0, y1

def centre(k):
    x0, x1, y0, y1 = bbox(k)
    return (x0 + x1) / 2, (y0 + y1) / 2

def inside(k, x, y):
    px, py = int(x * s), int(H - y * s)
    return 0 <= px < W and 0 <= py < H and masks[k][py, px]

def arrow(src, dst, p, q):
    """Shorten the segment p->q so it starts GAP after leaving `src` and ends GAP before reaching `dst`."""
    p, q = np.array(p, float), np.array(q, float)
    L = np.linalg.norm(q - p); d = (q - p) / L
    ts = np.linspace(0, L, int(L * s * 4))
    t_exit = max(t for t in ts if inside(src, *(p + t * d)))
    t_enter = min(t for t in ts if t > t_exit and inside(dst, *(p + t * d)))
    return p + (t_exit + GAP) * d, p + (t_enter - GAP) * d

c = {k: centre(k) for k in masks}
top_y = (c['helpful'][1] + c['harm'][1] + c['monitor'][1]) / 3
bot_y = (c['brain'][1] + c['actor'][1]) / 2
left_x = (c['helpful'][0] + c['brain'][0]) / 2
mid_x = (c['harm'][0] + c['actor'][0]) / 2

arrows = {
    'redteam':   arrow('helpful', 'harm', (left_x, top_y), (mid_x, top_y)),
    'train':     arrow('harm', 'monitor', (mid_x, top_y), (c['monitor'][0], top_y)),
    'instruct':  arrow('brain', 'helpful', (left_x, bot_y), (left_x, top_y)),
    'posttrain': arrow('brain', 'actor', (left_x, bot_y), (mid_x, bot_y)),
    'safety':    arrow('harm', 'actor', (mid_x, top_y), (mid_x, bot_y)),
    'flag':      arrow('monitor', 'actor', c['monitor'], c['actor']),
}

def pt(v):
    return '(%.2f, %.2f)' % tuple(v)

def mid(a):
    return (a[0] + a[1]) / 2

out = []
w = out.append
for k in ['redteam', 'train', 'instruct', 'posttrain', 'safety']:
    w(r'\draw[arr] %s -- %s;' % (pt(arrows[k][0]), pt(arrows[k][1])))
w(r'\draw[arr, densely dotted] %s -- %s;' % (pt(arrows['flag'][0]), pt(arrows['flag'][1])))
w(r'\node[elab, above=1.5pt] at %s {red-team};' % pt(mid(arrows['redteam'])))
w(r'\node[elab, above=1.5pt] at %s {train};' % pt(mid(arrows['train'])))
w(r'\node[elab, above=1.5pt] at %s {post-train};' % pt(mid(arrows['posttrain'])))
w(r'\node[elab, right=2pt, align=left] at %s {instruction\\tune};' % pt(mid(arrows['instruct'])))
w(r'\node[elab, left=2pt, align=right] at %s {safety\\train};' % pt(mid(arrows['safety'])))
w(r'\node[elab, below right=1pt and 2pt] at %s {flag};' % pt(mid(arrows['flag'])))
for k, text in [('helpful', r'Helpful-only\\model'), ('harm', r'Harm\\dataset'), ('monitor', 'Monitor')]:
    x0, x1, y0, y1 = bbox(k)
    w(r'\node[iname, anchor=south] at (%.2f, %.2f) {%s};' % ((x0 + x1) / 2, y1 + NAME_GAP, text))
for k, text in [('brain', r'Pre-trained\\base model'), ('actor', r'Deployed\\actor')]:
    x0, x1, y0, y1 = bbox(k)
    w(r'\node[iname, anchor=north] at (%.2f, %.2f) {%s};' % ((x0 + x1) / 2, y0 - NAME_GAP, text))
print('\n'.join(out))
