import os, copy
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pptx import Presentation
from pptx.util import Cm, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.oxml.ns import qn
from lxml import etree

OUT = os.path.dirname(os.path.abspath(__file__))
FA = FontProperties(fname='/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/fontawesome5/FontAwesome5Free-Solid-900.otf')

def icon(name, char, color):
    fig = plt.figure(figsize=(4, 4), dpi=150)
    fig.text(0.5, 0.5, char, fontproperties=FA, fontsize=200, color=color, ha='center', va='center')
    p = os.path.join(OUT, name + '.png')
    fig.savefig(p, transparent=True, bbox_inches='tight', pad_inches=0.02); plt.close(fig)
    return p

def split_shield(name, left, right, frac, outline):
    # shield filled with `left` colour over the left `frac` of its width and `right` over the rest,
    # with an `outline`-coloured border
    from matplotlib.textpath import TextPath
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path
    # FA5 has no fully solid shield, so keep only the outer outline of 'shield-alt' and fill that
    glyph = TextPath((0, 0), '\uf3ed', size=100, prop=FA)
    outer = max(glyph.to_polygons(), key=lambda poly: len(poly))
    path = Path(outer, closed=True)
    ext = path.get_extents(); x0, y0, x1, y1 = ext.x0, ext.y0, ext.x1, ext.y1
    m = 0.08 * (x1 - x0)  # margin so the outline stroke is not cropped
    fig, ax = plt.subplots(figsize=(4, 4 * (y1 - y0 + 2 * m) / (x1 - x0 + 2 * m)), dpi=150)
    ax.set_xlim(x0 - m, x1 + m); ax.set_ylim(y0 - m, y1 + m); ax.axis('off'); ax.set_position([0, 0, 1, 1])
    xcut = x0 + frac * (x1 - x0)
    for col, (xa, xb) in [(left, (x0, xcut)), (right, (xcut, x1))]:
        patch = PathPatch(path, facecolor=col, edgecolor='none')
        ax.add_patch(patch)
        patch.set_clip_path(Rectangle((xa, y0), xb - xa, y1 - y0, transform=ax.transData))
    ax.add_patch(PathPatch(path, facecolor='none', edgecolor=outline, linewidth=24, joinstyle='round'))
    p = os.path.join(OUT, name + '.png')
    fig.savefig(p, transparent=True, pad_inches=0); plt.close(fig)
    return p

SHIELD_RED, SHIELD_GREEN = '#A03535', '#2A7A46'
RED, GREEN = SHIELD_RED, SHIELD_GREEN  # robots use the same shades as the shields

def disk_stack(name, colours, gap_lw=14):
    # database-style stack of disks, one per colour (listed bottom to top), separated by thin white gaps
    from matplotlib.patches import Rectangle, Ellipse
    W, e, t, g = 1.0, 0.30, 0.14, 0.05  # width, ellipse height, disk thickness, gap
    n = len(colours); H = n * t + (n - 1) * g + e
    m = 0.03
    fig, ax = plt.subplots(figsize=(4, 4 * (H + 2 * m) / (W + 2 * m)), dpi=150)
    ax.set_xlim(-W / 2 - m, W / 2 + m); ax.set_ylim(-m, H + m); ax.axis('off'); ax.set_position([0, 0, 1, 1])
    def shapes(y0):
        yc = y0 + e / 2
        return [Rectangle((-W / 2, yc), W, t), Ellipse((0, yc), W, e), Ellipse((0, yc + t), W, e)]
    for i, col in enumerate(colours):
        y0 = i * (t + g)
        for sh in shapes(y0):  # white halo first, so each disk cuts a gap into the one below
            sh.set_facecolor('white'); sh.set_edgecolor('white'); sh.set_linewidth(gap_lw); ax.add_patch(sh)
        for sh in shapes(y0):
            sh.set_facecolor(col); sh.set_edgecolor('none'); ax.add_patch(sh)
    p = os.path.join(OUT, name + '.png')
    fig.savefig(p, transparent=True, pad_inches=0); plt.close(fig)
    return p

# low-saturation reds for the five harm-dataset disks (listed bottom to top), in shuffled order
HARM_REDS = ['#A66B6B', '#C99C9C', '#7E4646', '#B88383', '#935757']

icons = {
    'base':    icon('base', '\uf5dc', '#666666'),
    'helpful': icon('helpful', '\uf544', RED),
    'harm':    disk_stack('harm', HARM_REDS),
    'monitor': icon('monitor', '\uf06e', '#000099'),
    'actor':   icon('actor', '\uf544', GREEN),
    # helpful-only: 80% red (left), 20% green (right); deployed actor: the opposite
    'shield_helpful': split_shield('shield_helpful', SHIELD_RED, SHIELD_GREEN, 0.8, outline=SHIELD_RED),
    'shield_actor':   split_shield('shield_actor', SHIELD_GREEN, SHIELD_RED, 0.8, outline=SHIELD_GREEN),
}

s = 2.4  # cm per TikZ cm
X0, Y0 = 1.2, 2.2
def X(x): return Cm((x + X0) * s)
def Y(y): return Cm((Y0 - y) * s)

prs = Presentation()
prs.slide_width, prs.slide_height = Cm(8.9 * s), Cm(5.2 * s)
slide = prs.slides.add_slide(prs.slide_layouts[6])
FONT = 'Palatino'

def pic(key, x, y, h):
    from PIL import Image
    w0, h0 = Image.open(icons[key]).size
    hh = h * s; ww = hh * w0 / h0
    slide.shapes.add_picture(icons[key], Cm((x + X0) * s - ww / 2), Cm((Y0 - y) * s - hh / 2), Cm(ww), Cm(hh)).name = key

def text(t, x, y, size, color=RGBColor(0, 0, 0), w=2.0, h=0.6, name=None):
    tb = slide.shapes.add_textbox(X(x - w / 2), Y(y + h / 2), Cm(w * s), Cm(h * s))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(t.split('\n')):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.CENTER
        r = para.add_run(); r.text = line
        r.font.size = Pt(size); r.font.name = FONT; r.font.color.rgb = color

def style_line(ln_parent, dashed=False, head=True):
    ln = ln_parent.find(qn('a:ln'))
    if ln is None:
        ln = etree.SubElement(ln_parent, qn('a:ln'))
    ln.set('w', str(Pt(1.25)))
    for child in list(ln): ln.remove(child)
    fill = etree.SubElement(ln, qn('a:solidFill'))
    etree.SubElement(fill, qn('a:srgbClr')).set('val', '000000')
    if dashed: etree.SubElement(ln, qn('a:prstDash')).set('val', 'dash')
    if not head: return
    tail = etree.SubElement(ln, qn('a:tailEnd')); tail.set('type', 'triangle'); tail.set('w', 'med'); tail.set('len', 'med')

def arrow(p, q, dashed=False, name=None, head=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, X(p[0]), Y(p[1]), X(q[0]), Y(q[1]))
    if name: c.name = name
    style_line(c._element.spPr, dashed, head)

def polyarrow(points, name=None):
    fb = slide.shapes.build_freeform(X(points[0][0]), Y(points[0][1]), scale=1.0)
    fb.add_line_segments([(X(x), Y(y)) for x, y in points[1:]], close=False)
    shp = fb.convert_to_shape()
    if name: shp.name = name
    shp.fill.background()
    style_line(shp._element.spPr)

GREY = RGBColor(0x55, 0x55, 0x55)
# icons
pic('base', 0, 0, 0.8); pic('helpful', 2.3, 0, 0.8); pic('harm', 4.5, 0, 0.8)
pic('monitor', 6.7, 1.3, 0.6); pic('actor', 6.7, -1.3, 0.8)
pic('shield_helpful', 2.97, 0.08, 0.36)
pic('shield_actor', 7.37, -1.2, 0.36)
# names
NS = 17
text('Pre-trained\nbase model', 0, -0.75, NS, name='label: base')
text('Helpful-only\nmodel', 2.3, -0.75, NS, name='label: helpful-only')
text('Harm\ndataset', 4.5, -0.75, NS, name='label: harm dataset')
text('Monitor', 6.7, 1.85, NS, h=0.3, name='label: monitor')
text('Deployed\nactor', 6.7, -2.0, NS, name='label: actor')
# edges
ES = 12
arrow((0.5, 0), (1.8, 0), name='arrow: instruction tuning')
text('instruction\ntuning', 1.15, 0.32, ES, GREY, w=1.2, h=0.4)
arrow((3.25, 0), (4.05, 0), name='arrow: red-teaming')
text('red-\nteaming', 3.65, 0.32, ES, GREY, w=1.0, h=0.4)
arrow((4.9, 0.35), (6.2, 1.15), name='arrow: train')
text('train', 5.35, 0.95, ES, GREY, w=0.8, h=0.25)
arrow((4.9, -0.35), (6.2, -1.15), name='arrow: safety training')
text('safety\ntraining', 5.85, -0.5, ES, GREY, w=1.0, h=0.4)
arrow((6.7, 0.95), (6.7, -0.82), dashed=True, name='arrow: flags outputs')
text('flags\noutputs', 7.15, 0.05, ES, GREY, w=0.8, h=0.4)
arrow((0, -1.15), (0, -2.6), head=False, name='arrow: post-training 1')
arrow((0, -2.6), (6.7, -2.6), head=False, name='arrow: post-training 2')
arrow((6.7, -2.6), (6.7, -2.4), name='arrow: post-training 3')
text('post-training', 3.35, -2.8, ES, GREY, w=1.6, h=0.25)

prs.save(os.path.join(OUT, 'fig1b_recipe.pptx'))
print('saved')
