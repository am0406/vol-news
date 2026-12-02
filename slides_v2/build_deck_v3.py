"""Alternative slide deck (PowerPoint), built from results/*.csv only (aggregates, no firm-level data).

  python slides_v2/build_deck_v3.py [output.pptx]      ->  default slides_v2/slides_v3_Julien.pptx      (needs python-pptx)

Every number on a slide is read from results/ (or from slides/numbers.tex, the paper's verified macros); only labels and
wording are typed. Charts are native PowerPoint charts (right-click > Edit Data). Speaker notes hold the talking points, the
speaker tag, the time for the slide, the cumulative time, and the source file of each number. The frozen results in results/
are the official numbers; this script never writes there.

Colour roles (the same on every slide): teal = text (what we test), orange = the network (what works),
gray = baselines and placebos, red = a negative gain, navy = benchmark bar and text. A gray tag marks exploratory material.
"""
import os
import re
import sys
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, 'results')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'slides_v3_Julien.pptx')

INK, MUTED, GRAY = '1B2433', '3F4A5C', 'A7B0BC'
TEAL, ORANGE, RED, LIGHT, WHITE, SOFT = '0B6E99', 'D9731A', 'B23A2E', 'F1F4F8', 'FFFFFF', 'C8D0DC'
FONT = 'Calibri'


def rgb(h):
    return RGBColor.from_string(h)


# ---------------------------------------------------------------------------------------------- data
def csv(name):
    return pd.read_csv(os.path.join(RES, f'{name}.csv'))


NUMBERS_TEX = open(os.path.join(ROOT, 'slides', 'numbers.tex'), encoding='utf8').read()


def macro(name):
    """value of a paper macro in slides/numbers.tex (numbers already verified against the paper)"""
    m = re.search(r'\\newcommand\{\\' + name + r'\}\{(.*?)\}\s*$', NUMBERS_TEX, flags=re.M)
    assert m, f'macro {name} not found'
    return m.group(1).replace('\\%', '%').replace('$-$', '-')


def pooled_gains():
    """gain vs R2 (percent of R2's MSE), Clark-West t and R2OOS for every rung with a pooled row in the result files."""
    out, cw, oos = {}, {}, {}
    for f in ['metrics', 'p4_text_metrics', 'p7_llm_metrics', 'p8_benchmarks']:
        d = csv(f)
        if 'period' in d.columns:
            d = d[d['period'] == 'pooled']
        tcol = 'cw_t' if 'cw_t' in d.columns else ('t' if 't' in d.columns else None)
        for _, r in d.iterrows():
            out.setdefault(r['rung'], 100 * r['gain_vs_r2'])
            oos.setdefault(r['rung'], r['r2_oos'])
            if tcol and pd.notna(r[tcol]):
                cw.setdefault(r['rung'], float(r[tcol]))
    nn = csv('p4_nn_gain_vs_r2').set_index('period')
    out['R10'], out['R10b'] = 100 * nn.loc['pooled', 'R10'], 100 * nn.loc['pooled', 'R10b']
    return out, cw, nn, oos


G, CWT, NN, OOS = pooled_gains()
for needed in ['R1', 'R3', 'R4', 'R4en', 'R6', 'R7', 'R8', 'R8noLLM', 'R10', 'R10b', 'R10llm']:
    assert needed in G, f'no pooled gain found for {needed} in results/'
B = csv('p8_benchmarks').set_index('rung')
NNT = csv('p4_nn_tests')
SHOCK = csv('p6_shock_weeks')
SUB = csv('p6_subsamples')
PL = csv('p4_placebo_R4')
PLR = csv('p4_placebo_R4_rank').set_index(csv('p4_placebo_R4_rank').columns[0])['value']
TXT = csv('p4_text_metrics')
N_TEST = int(B.loc['R1', 'n'])
R1_OOS = float(B.loc['R1', 'r2_oos'])
t_r4, t_r7 = float(B.loc['R4', 't']), float(B.loc['R7', 't'])
plac = PL[PL['period'] == 'pooled']
plac_gain, plac_t = 100 * plac['gain_vs_r2'].to_numpy(), plac['cw_t'].to_numpy()
real_gain, real_t = G['R4'], t_r4
n_above = int((plac_t > 1.645).sum())
t_max = float(PLR['placebo_cw_t_max'])
shock = SHOCK.set_index(['subsample', 'rung'])['gain_vs_r2'] * 100
shock_names = list(SHOCK['subsample'].unique())
shock_n = SHOCK.drop_duplicates('subsample').set_index('subsample')['n']
ratio_nn = G['R10b'] / G['R4']
tl = csv('tuning_log')
n_shrunk = int((tl[tl['rung'] == 'R7']['max_shrinkage'].astype(str) == 'True').sum())
real_rank_gain = int((plac_gain > real_gain).sum()) + 1
real_rank_t = int((plac_t > real_t).sum()) + 1
earn_nn = float(SUB.set_index(['subsample', 'rung']).loc[('earnings weeks', 'R10b'), 'gain_vs_r2']) * 100
NN90 = f'{round(ratio_nn, -1):.0f}'


def ordinal(n):
    return f'{n}{"th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")}'


# ---------------------------------------------------------------------------------------------- helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
LAYOUT_TITLE_ONLY = prs.slide_layouts[5]
M = 0.6
W = 13.333 - 2 * M
CONTENT_Y = 1.6
CUM = [0.0]


def mmss(x):
    return f'{int(x)}:{int(round((x - int(x)) * 60)):02d}'


def text(slide, x, y, w, h, s, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, line in enumerate(s if isinstance(s, list) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), bold, italic, FONT
        r.font.color.rgb = rgb(color)
    return box


def set_notes(slide, speaker, minutes, body, source=None, backup=False):
    if backup:
        head = '[Backup: only if asked]'
    else:
        CUM[0] += minutes
        head = f'[{speaker} | {mmss(minutes)} | cumulative {mmss(CUM[0])}]'
    tail = f'\n\nSource: {source}' if source else ''
    slide.notes_slide.notes_text_frame.text = f'{head}\n{body}{tail}'


def new_slide(title, dark=False, size=32):
    s = prs.slides.add_slide(LAYOUT_TITLE_ONLY)
    if dark:
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(INK)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(M), Inches(0.4), Inches(W), Inches(1.1)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.text = ''
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    r.font.size, r.font.bold, r.font.name = Pt(size), True, FONT
    r.font.color.rgb = rgb(WHITE if dark else INK)
    return s


def card(slide, x, y, w, h, fill=LIGHT):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def stat_card(slide, x, y, w, h, big, small, big_color=TEAL, big_size=44, small_size=20):
    card(slide, x, y, w, h)
    text(slide, x + 0.3, y + 0.25, w - 0.6, 0.9, big, size=big_size, bold=True, color=big_color)
    off = big_size / 72 * 1.3
    text(slide, x + 0.3, y + 0.25 + off, w - 0.6, h - 0.5 - off, small, size=small_size, color=INK)


def lab(v, d=3):
    """data label with a little air between the bar end and the text"""
    s_ = f'{v:+.{d}f}%'
    return (chr(160) * 2 + s_) if v >= 0 else (s_ + chr(160) * 2)


def style_axes(chart, horizontal, show_cat_labels=True, label_size=14):
    ca, va = chart.category_axis, chart.value_axis
    va.visible = False
    va.has_major_gridlines = False
    ca.has_major_gridlines = False
    ca.format.line.color.rgb = rgb(GRAY)
    ca.tick_labels.font.size = Pt(label_size)
    ca.tick_labels.font.name = FONT
    ca.tick_labels.font.color.rgb = rgb(INK)
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW if show_cat_labels else XL_TICK_LABEL_POSITION.NONE
    if horizontal:
        ca.reverse_order = True


def bar_chart(slide, x, y, w, h, cats, vals, colors, fmt, horizontal=True, label_size=16, gap=55, show_cat_labels=True,
              point_labels=True, vmax=None, vmin=None, labels=None):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series('value', [float(v) for v in vals])
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_legend = False
    ch.has_title = False
    ch.font.name = FONT
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.vary_by_categories = False
    ser = plot.series[0]
    ser.invert_if_negative = False
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(c)
        inv = OxmlElement('c:invertIfNegative')      # keep the colour on negative bars (else PowerPoint paints them white)
        inv.set('val', '0')
        ser._element.get_or_add_dPt_for_point(i).insert(1, inv)
    if labels is not None:
        for i, lb in enumerate(labels):
            dl = ser.points[i].data_label
            dl.has_text_frame = True
            dl.text_frame.text = lb
            run = dl.text_frame.paragraphs[0].runs[0]
            run.font.size, run.font.bold, run.font.name = Pt(label_size), True, FONT
            run.font.color.rgb = rgb(INK)
            dl.position = XL_LABEL_POSITION.OUTSIDE_END
    elif point_labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = fmt, False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        dl.font.size, dl.font.name, dl.font.bold = Pt(label_size), FONT, True
        dl.font.color.rgb = rgb(INK)
    style_axes(ch, horizontal, show_cat_labels, label_size)
    if vmin is None and min(vals) < 0:
        vmin = min(vals) * (2.2 if horizontal else 1.3)
    if vmax is not None:
        ch.value_axis.maximum_scale = vmax
    if vmin is not None:
        ch.value_axis.minimum_scale = vmin
    return ch


PCT3 = '+0.000"%";-0.000"%";0.000"%"'
PAD3 = '"' + chr(160) * 2 + '"+0.000"%";-0.000"%""' + chr(160) * 2 + '"'      # value label with a gap to the bar


def strip_chart(slide, x, y, w, h, plac_vals, real, xmin, xmax, unit, fmt, axis_title, cutoff=None, cutoff_name=None,
                real_label=None, max_label=None):
    """One-axis strip plot: gray dots = shuffled placebos, teal dot = real tf-idf, optional dashed cutoff line.
    The vertical position of the gray dots is random jitter (fixed seed) and carries no information."""
    rng = np.random.default_rng(35137)
    xy = XyChartData()
    ps = xy.add_series('Shuffled text (20 placebos)')
    for g_ in plac_vals:
        ps.add_data_point(float(g_), float(rng.uniform(-0.8, 0.8)))
    rs = xy.add_series('Real tf-idf')
    rs.add_data_point(float(real), 0.0)
    line_name = cutoff_name or 'Zero gain'
    zs = xy.add_series(line_name)
    zero = 0.0 if cutoff is None else cutoff
    zs.add_data_point(zero, -1.2)
    zs.add_data_point(zero, 1.2)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(x), Inches(y), Inches(w), Inches(h), xy).chart
    ch.has_title = False
    ch.font.name = FONT
    ch.has_legend = True
    ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    ch.legend.font.size = Pt(16)
    ch.legend.font.name = FONT
    series = list(ch.plots[0].series)
    for ser, colr, size in zip(series, [GRAY, TEAL, GRAY], [14, 24, 2]):
        ser.smooth = False
        if ser.name == line_name:
            ser.marker.style = XL_MARKER_STYLE.NONE
            ser.format.line.color.rgb = rgb(INK if cutoff is not None else GRAY)
            ser.format.line.width = Pt(2 if cutoff is not None else 1.5)
            if cutoff is not None:
                ser.format.line.dash_style = MSO_LINE.DASH
            continue
        ser.format.line.fill.background()
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = size
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(colr)
        ser.marker.format.line.color.rgb = rgb(WHITE)
    for si, pi, lb, col in ([(1, 0, real_label, TEAL)] if real_label else []) + (
            [(0, int(np.argmax(plac_vals)), max_label, MUTED)] if max_label else []):
        dl = series[si].points[pi].data_label
        dl.has_text_frame = True
        dl.text_frame.text = lb
        run = dl.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold, run.font.name = Pt(16), True, FONT
        run.font.color.rgb = rgb(col)
        dl.position = XL_LABEL_POSITION.ABOVE
    xa, ya = ch.category_axis, ch.value_axis
    xa.minimum_scale, xa.maximum_scale, xa.major_unit = xmin, xmax, unit
    xa.tick_labels.number_format, xa.tick_labels.number_format_is_linked = fmt, False
    xa.tick_labels.font.size = Pt(16)
    xa.tick_labels.font.name = FONT
    xa.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    xa.has_major_gridlines = False
    xa.has_title = True
    xa.axis_title.text_frame.text = axis_title
    xa.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(16)
    xa.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    xa.axis_title.text_frame.paragraphs[0].runs[0].font.name = FONT
    xa.format.line.color.rgb = rgb(GRAY)
    ya.minimum_scale, ya.maximum_scale = -1.2, 1.2
    ya.visible = False
    ya.has_major_gridlines = False
    return ch


from pptx.enum.shapes import MSO_CONNECTOR
from PIL import Image


# ---------------------------------------------------------------------------------------------- drawing helpers (from Alan's deck)
def line(slide, x1, y1, x2, y2, color=INK, width=2, arrow=False, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE.DASH
    if arrow:
        ln = c.line._get_or_add_ln()
        tail = OxmlElement('a:tailEnd')
        tail.set('type', 'triangle')
        ln.append(tail)
    return c


def polyline(slide, pts, color=INK, width=3):
    fb = slide.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]))
    fb.add_line_segments([(Inches(x), Inches(y)) for x, y in pts[1:]], close=False)
    shp = fb.convert_to_shape()
    shp.fill.background()
    shp.line.color.rgb = rgb(color)
    shp.line.width = Pt(width)
    shp.shadow.inherit = False
    return shp


def runs_box(slide, x, y, w, h, runs, size=22, color=INK):
    """one paragraph made of (text, colour, bold) runs, so single tokens can be coloured"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    for txt, col, bold in runs:
        r = p.add_run()
        r.text = txt
        r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT
        r.font.color.rgb = rgb(col or color)
    return box


def pill(slide, x, y, w, h, label, fill=TEAL, color=WHITE, size=18, bold=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = 0.18
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = label if isinstance(label, list) else [label]
    for i, ln_ in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = ln_
        r.font.size, r.font.bold, r.font.name = Pt(size), bold if i == 0 else False, FONT
        r.font.color.rgb = rgb(color)
    return shp


def bar_msg(slide, y, msg, h=0.75, size=20):
    """dark takeaway strip along the bottom of a slide"""
    pill(slide, M, y, W, h, msg, fill=INK, color=WHITE, size=size, bold=False)


# ================================================================================ 1 title (states the answer)
s = prs.slides.add_slide(LAYOUT_TITLE_ONLY)
s.background.fill.solid()
s.background.fill.fore_color.rgb = rgb(INK)
t = s.shapes.title
t.left, t.top, t.width, t.height = Inches(M), Inches(1.5), Inches(W), Inches(2.0)
t.text_frame.word_wrap = True
t.text_frame.margin_left = t.text_frame.margin_top = 0
t.text_frame.text = ''
p = t.text_frame.paragraphs[0]
p.alignment = PP_ALIGN.LEFT
r = p.add_run()
r.text = 'Can financial news improve short-horizon stock volatility forecasts?'
r.font.size, r.font.bold, r.font.name = Pt(44), True, FONT
r.font.color.rgb = rgb(WHITE)
text(s, M, 3.9, W, 0.5, 'Does a company’s news predict its volatility next week, beyond a strong benchmark?', size=22, color=SOFT)
text(s, M, 4.9, 9.6, 0.9, f'Short answer: almost nothing. A neural network on plain, non-text features gains about {NN90} times more.',
     size=24, bold=True, color=ORANGE)
polyline(s, [(10.0, 6.3), (10.4, 6.5), (10.8, 6.35), (11.0, 5.5), (11.25, 6.4), (11.5, 5.95), (11.8, 6.3), (12.1, 6.15), (12.7, 6.25)],
         color=ORANGE, width=3)
text(s, M, 6.2, 9.0, 0.9, ['BUSN 35137 final project, December 2026',
                           "Aabir Mukherjee, Alan Rodal, Jashith Sachdeva, Julien L'Her"], size=16, color=SOFT)
set_notes(s, 'Speaker 1', 0.75,
          "Each of us introduces ourselves. Picture reading every headline about Apple last week. Could you forecast how wild its stock "
          "will be next week? We tested that on 4.8 million headlines and about 500 firms. The answer is almost no: headlines add a few "
          f"hundredths of a percent over a good benchmark. What does help is not text: a small neural network on the same plain, "
          f"non-text features gains about {NN90} times more.")

# ================================================================================ 2 why this is hard (Alan's three cards)
s = new_slide('Why this is hard: the benchmark is strong and look-ahead is easy', size=30)
cw3 = (W - 2 * 0.35) / 3
cards3 = [('Volatility is persistent', 'A stock that was jumpy last week will probably be jumpy next week. Past volatility, the VIX and the earnings calendar already explain a lot.'),
          ('News volume is informative', 'Lots of headlines means something is happening. Text has to beat how much news there is, not just the benchmark.'),
          ('Look-ahead is easy', 'Language models have read the future. A model that sees “Apple, 2020” may simply remember what happened next.')]
for i, (head, body) in enumerate(cards3):
    x = M + i * (cw3 + 0.35)
    card(s, x, 1.75, cw3, 3.55)
    pill(s, x + 0.3, 2.0, 0.6, 0.6, str(i + 1), fill=TEAL, size=24, shape=MSO_SHAPE.OVAL)
    text(s, x + 1.05, 2.05, cw3 - 1.3, 0.8, head, size=22, bold=True, color=INK)
    text(s, x + 0.3, 2.95, cw3 - 0.6, 2.3, body, size=20)
bar_msg(s, 5.65, 'So the bar is high, and much of the project is about clearing it honestly.')
set_notes(s, 'Speaker 1', 0.75,
          "Three reasons this is hard. One: volatility is persistent, so past volatility, the VIX and earnings dates already explain a lot. "
          "Two: news volume is itself informative, so text has to beat how much news there is, not just the benchmark. Three: look-ahead "
          "is easy. A language model that sees Apple in 2020 may simply remember what happened next. So the bar is high, and much of the "
          "project is about clearing it honestly.")

# ================================================================================ 3 data and the timing rule (Alan's setup drawing)
s = new_slide('Setup: the data, and a strict timing rule', size=32)
big3 = [(macro('NFirmWeeks'), 'firm-weeks: point-in-time S&P 500, 2010–2023, about 496 firms a week'),
        (f'{macro("NHeadlinesM")} M', 'RavenPack headlines after relevance, novelty and duplicate filters'),
        (f'{N_TEST:,}', 'test firm-weeks, 2019–2023, including the COVID crash and 2022')]
for i, (big, small) in enumerate(big3):
    stat_card(s, M, 1.7 + i * 1.75, 4.5, 1.6, big, small, big_color=[TEAL, INK, TEAL][i], big_size=34, small_size=17)
text(s, 5.6, 1.7, 7.1, 0.5, 'Timing: only what is known before Monday 00:00', size=22, bold=True)
text(s, 8.0, 2.35, 2.2, 0.35, 'Monday 00:00', size=16, bold=True, align=PP_ALIGN.CENTER)
pill(s, 5.6, 2.8, 2.9, 0.85, 'news [W − 7 days, W)', fill='DCEBF3', color=INK, size=20)
line(s, 9.05, 2.7, 9.05, 4.3, color=INK, width=2.5)
pill(s, 9.35, 2.8, 3.35, 0.85, 'target: week W', fill='E8ECF1', color=INK, size=20)
pill(s, 5.6, 3.8, 2.9, 0.3, '', fill=GRAY)
text(s, 5.6, 4.15, 3.4, 0.6, 'prices and VIX: trading days before W', size=17, color=MUTED)
text(s, 5.6, 4.95, 7.1, 1.9,
     ['Target: log realized volatility over the trading days of week W.',
      'Prices: CRSP. Earnings dates: IBES and Compustat. VIX: FRED.'], size=20)
set_notes(s, 'Speaker 1', 1.0,
          "The data are 14 years of S&P 500 firms and their news: about 362 thousand firm-weeks and 4.8 million RavenPack headlines. We "
          "test on 2019 to 2023, 128 thousand firm-weeks, which include the COVID crash and 2022. The key design rule is timing. To forecast "
          "week W we use only information known before Monday at midnight: news from the previous seven days, and prices and the VIX from "
          "trading days before the week. The target is the log realized volatility over the trading days of week W. Prices come from "
          "CRSP, earnings dates from IBES and Compustat, and the VIX from FRED.",
          source='paper Section 2; results/p1_panel_overview.csv, p1_news_funnel.csv')

# ================================================================================ 4 masking (Alan's example)
s = new_slide('Masking: read the news, don’t recognize the firm', size=32)
card(s, M, 1.7, 5.6, 1.9)
text(s, M + 0.3, 1.85, 5.0, 0.35, 'RAW HEADLINE (illustrative)', size=14, bold=True, color=MUTED)
runs_box(s, M + 0.3, 2.3, 5.0, 1.2,
         [('Micron (MU)', RED, True), (' shares jump after ', None, False), ('FY2019', RED, True), (' guidance beat, ', None, False),
          ('Nov. 23', RED, True)], size=22)
line(s, 6.4, 2.65, 7.0, 2.65, color=TEAL, width=3, arrow=True)
card(s, 7.15, 1.7, 5.6 - 0.02, 1.9)
text(s, 7.45, 1.85, 5.0, 0.35, 'WHAT EVERY MODEL SEES', size=14, bold=True, color=MUTED)
runs_box(s, 7.45, 2.3, 5.0, 1.2,
         [('[FIRM] ([FIRM])', TEAL, True), (' shares jump after ', None, False), ('[YEAR]', TEAL, True), (' guidance beat, ', None, False),
          ('[DATE]', TEAL, True)], size=22)
text(s, M, 4.0, 7.3, 2.9,
     ['Why: a model can’t recall what happened to “Apple in 2020”, and tf-idf can’t learn that “Tesla” means volatile.',
      f'An audit caught missed forms (“ExxonMobil”): leftover own-firm name headlines fell from {macro("LeftoverBefore")} to {macro("LeftoverAfter")}.'],
     size=20)
stat_card(s, 8.4, 3.95, 4.3, 2.5, '42.5%', 'of 200 masked pilot firm-weeks where the LLM still named the firm (an upper bound)',
          big_color=RED, big_size=40, small_size=18)
set_notes(s, 'Speaker 1', 0.75,
          "To stop models from simply recognizing the firm, every text a model sees has the company's names and tickers replaced by a "
          "token, and years and dates hidden. The example is illustrative. That means a model cannot recall what happened to Apple in "
          "2020, and tf-idf cannot learn that Tesla means volatile. Masking is imperfect: an audit caught missed forms like ExxonMobil, and in "
          "a probe on 200 masked pilot firm-weeks an LLM still named the company 42.5 percent of the time, which is an upper bound. We "
          "report that openly, and look-ahead of this kind is expected to inflate a gain, not hide one.",
          source='paper Sections 2 and 8; results/p6_masking_fix_leftovers.csv, p7_llm_gate.csv')

# ================================================================================ 5 the ladder (Alan's drawing)
s = new_slide('The ladder: one base, smarter and smarter readings of the news', size=30)
text(s, M, 1.62, W, 0.4, 'more sophisticated reading of the headlines', size=16, color=MUTED, align=PP_ALIGN.CENTER)
line(s, M + 0.4, 2.1, M + W - 0.4, 2.1, color=MUTED, width=2, arrow=True)
blocks = [('R3 Dictionary', 'word lists', 1.0, 'A9CFE0', INK), ('R4 tf-idf', 'word counts', 1.2, '7FB6D0', INK),
          ('R6 Embeddings', 'meaning vectors', 1.4, '4F9CBF', WHITE), ('R7 LLM labels', 'event, tone, risk', 1.65, '2A83AB', WHITE),
          ('R8 All text', 'stacked together', 1.95, '0B6E99', WHITE)]
base_y = 4.55
bw_, gap_ = 2.0, 0.28
x0_ = M + (W - (5 * bw_ + 4 * gap_)) / 2
for i, (a_, b_, h_, fill, col) in enumerate(blocks):
    pill(s, x0_ + i * (bw_ + gap_), base_y - h_, bw_, h_, [a_, b_], fill=fill, color=col, size=18)
pill(s, M + 0.3, base_y + 0.1, W - 0.6, 0.55, 'R2 = R1 + news volume: the reference every text model must beat', fill=MUTED, size=18,
     bold=True)
pill(s, M + 0.3, base_y + 0.72, W - 0.6, 0.62,
     'R1 benchmark (OLS): past volatility, returns, size, turnover, industry, VIX, earnings dates', fill=INK, size=17, bold=True)
text(s, M + 0.3, base_y + 1.42, W - 0.6, 0.35, 'R0 (yardstick): each firm’s own historical average', size=16, color=MUTED, align=PP_ALIGN.RIGHT)
bar_msg(s, 6.45, 'Each text model = R2 + a ridge regression on R2’s errors, so text only explains what R2 misses. Off the ladder: a neural network '
        'without text (R10b) and with text (R10).', h=0.8, size=17)
set_notes(s, 'Speaker 1', 1.25,
          "Here is the design in one picture. At the bottom, R0 is each firm's own historical average, our yardstick. R1 is the benchmark: "
          "past volatility, returns, size, turnover, industry, the VIX and earnings dates. R2 adds news volume, and R2 is the reference every "
          "text model must beat. On top sit the text readings, from simple to sophisticated: a dictionary of word lists, tf-idf word counts, "
          "sentence embeddings, labels from a large language model, and all of them stacked. Each text model is R2 plus a ridge regression "
          "fit on R2's errors, so text can only explain what R2 misses. Off the ladder is a neural network, without text and with text. "
          "Gain, from here on, means the share of R2's squared forecast error a method removes.",
          source='paper Section 3.1')

# ================================================================================ 6 benchmark (ours)
s = new_slide('The benchmark beats HAR-style and GARCH alone', size=32)
cats = ['GARCH(1,1), raw', 'GARCH(1,1), calibrated', 'HAR-style regression', 'Benchmark']
vals = [100 * B.loc['GARCH', 'r2_oos'], 100 * B.loc['GARCHcal', 'r2_oos'], 100 * B.loc['HAR', 'r2_oos'], 100 * R1_OOS]
bar_chart(s, M, CONTENT_Y, 7.8, 5.0, cats, vals, [GRAY, GRAY, GRAY, INK], '0"%"', horizontal=False, label_size=18, vmax=46, vmin=0)
stat_card(s, 8.9, CONTENT_Y + 0.2, 3.8, 2.9, f'{100 * R1_OOS:.0f}%',
          'of squared forecast error removed vs predicting each firm’s average volatility', big_size=54)
text(s, 8.9, CONTENT_Y + 3.4, 3.8, 1.8,
     'Out-of-sample R², higher is better. Benchmark = past volatility, size, VIX, earnings dates.', size=20, color=MUTED)
set_notes(s, 'Speaker 2', 1.25,
          "This is the bar text has to clear. Our benchmark removes 38 percent of the squared forecast error compared with just using "
          "each firm's own average volatility. The two textbook models, a HAR-style regression and a GARCH model, do worse on their own; "
          "raw GARCH is on a slightly different scale than our target, so we also show a version adjusted for that. Careful: 38 percent is "
          "against each firm's average. From here on, gain is against the benchmark with news volume, a much smaller number. GARCH adds "
          "about 0.4 percent to the benchmark, more than any text gain, yet it is not significant, while text's 0.04 percent looks "
          "significant; that mismatch is why we do not trust the usual test alone.",
          source='results/p8_benchmarks.csv (R2OOS vs each firm expanding mean, test years 2019-2023)')

# ================================================================================ 7 text adds almost nothing (ours)
s = new_slide('Text adds almost nothing: at best 0.04%')
names = [('tf-idf (word counts)', 'R4'), ('tf-idf, penalized (elastic net)', 'R4en'), ('Sentence embeddings', 'R6'),
         ('All text, no LLM', 'R8noLLM'), ('LLM labels', 'R7'), ('Dictionary (word lists)', 'R3')]
vals = [G[k] for _, k in names]
cols = [RED if v < 0 else TEAL for v in vals]
bar_chart(s, M, CONTENT_Y, 8.4, 5.0, [n for n, _ in names], vals, cols, PAD3, horizontal=True, label_size=18)
stat_card(s, 9.5, CONTENT_Y + 0.4, 3.2, 2.3, '4 in 10,000', 'best text gain: the tf-idf family, +0.04%', big_size=34)
text(s, 9.5, CONTENT_Y + 3.1, 3.2, 1.8, 'Gain = share of the benchmark’s squared error removed, vs the benchmark with news volume. Red is worse.',
     size=18, color=MUTED)
set_notes(s, 'Speaker 2', 1.25,
          "Same question, now with headlines. Each bar is the share of the benchmark's squared error a text method removes. Look at "
          "the scale: hundredths of a percent. The word-list dictionary is negative. tf-idf and its penalized version are the largest, "
          f"about 0.04 percent, and tf-idf looks significant: t is about {t_r4:.1f}. Embeddings and the LLM labels are not significantly "
          "different from zero. Notice that stacking all the text methods has a t of 2.9 while gaining less than tf-idf alone: "
          "significance is not tracking size. Hold that thought: a t of 4.2 is about to look much less impressive.",
          source='results/p4_text_metrics.csv, p7_llm_metrics.csv; gain vs R2')

# ================================================================================ 8 LLM labels (ours)
s = new_slide('LLM labels add nothing detectable')
cw2 = (W - 0.5) / 2
stat_card(s, M, CONTENT_Y + 0.2, cw2, 2.5, f'+{G["R7"]:.3f}%',
          f'gain vs the benchmark (t = {t_r7:.1f}); no detectable difference from tf-idf', big_size=54, small_size=22)
stat_card(s, M + cw2 + 0.5, CONTENT_Y + 0.2, cw2, 2.5, f'{n_shrunk} of 5 test years',
          'model tuning gave the LLM scores zero weight, so those years add no information', big_size=44, small_size=22)
card(s, M, CONTENT_Y + 3.0, W, 1.7)
text(s, M + 0.35, CONTENT_Y + 3.25, W - 0.7, 1.3,
     ['Claude Haiku scored every news firm-week (event, tone, uncertainty, materiality).',
      'Never checked against hand labels, so “no signal” and “noisy labels” look the same.'], size=24)
set_notes(s, 'Speaker 2', 0.75,
          "We had Claude Haiku read every news firm-week, 343 thousand of them, for about 37 dollars, and score it: event type, tone, "
          "uncertainty, materiality. The gain is 0.002 percent, t about 0.6. In three of five years the model tuning gave the scores "
          "zero weight, so the test is weak in those years. We never checked the labels against hand labels, so we cannot separate no "
          "signal from noisy labels. The same shuffle test on the LLM labels ranks 15th of 21 on gain and 20th on t.",
          source='results/p7_llm_tests.csv, p7_llm_gate.csv, p7_llm_pilot.csv, tuning_log.csv; spend from results/p7_llm_spend.csv')

# ================================================================================ 9 placebo (ours)
s = new_slide('Shuffled headlines pass the usual test too: 14 of 20 beat the 5% cutoff', size=30)
strip_chart(s, M, CONTENT_Y, 8.6, 4.2, plac_t, real_t, 1.0, 6.5, 1.0, '0.0',
            'Usual significance test: t-statistic (axis starts at 1)', cutoff=1.645, cutoff_name='5% cutoff (t = 1.645)',
            real_label=f'Real tf-idf: t = {real_t:.1f} ({ordinal(real_rank_t)} of 21)', max_label=f'Top shuffle: {t_max:.1f}')
text(s, M, CONTENT_Y + 4.4, 8.6, 1.0,
     'Placebo: each gray dot is the same firm and the same words, shuffled across that firm’s weeks. Vertical spread is random jitter.',
     size=18, color=MUTED)
stat_card(s, 9.5, CONTENT_Y + 0.2, 3.2, 2.6, f'{n_above} of 20', 'shuffles beat the 5% cutoff with no timely information',
          big_size=40, big_color=INK, small_size=20)
text(s, 9.5, CONTENT_Y + 3.1, 3.2, 2.2, 'Shuffled text still identifies the firm, so passing the usual test does not show timely news.',
     size=20, color=MUTED)
set_notes(s, 'Speaker 2', 2.5,
          "Key slide, so take it slowly. Each gray dot is one shuffle: we take a firm's headlines and scatter them across that firm's own "
          "weeks. That keeps the vocabulary and destroys the timing, so a shuffle contains no timely information. The horizontal axis is the "
          "usual significance test; further right looks more significant, and the dashed line is the standard five percent cutoff. "
          "Fourteen of the twenty shuffles are to the right of that line, even though they carry no real news timing. The teal dot is "
          f"the real tf-idf, at {real_t:.1f}: ahead of most shuffles but behind two of them, the highest reaching {t_max:.1f}. The shuffles "
          "still identify the firm, which the benchmark does not, so passing the usual test does not show that news timing matters. "
          "Real text does beat every shuffle on gain, but with only twenty shuffles that is the best result this design can show, about a "
          "one-in-twenty-one chance. So the honest summary is borderline at best. The placebo was run on tf-idf, the best text method. "
          "Over to Speaker 3 for what does work.",
          source='results/p4_placebo_R4.csv, p4_placebo_R4_rank.csv (20 within-firm permutations plus the real fit)')

# ================================================================================ 10 network (ours)
s = new_slide(f'A neural net on non-text features gains about {NN90}× more than text', size=30)
names = [('tf-idf', 'R4'), ('LLM labels', 'R7'), ('Neural net, no text', 'R10b'), ('Neural net + embeddings', 'R10'),
         ('Neural net + embeddings + LLM', 'R10llm')]
vals = [G[k] for _, k in names]
cols = [TEAL, TEAL, ORANGE, ORANGE, ORANGE]
bar_chart(s, M, CONTENT_Y, 8.4, 4.4, [n for n, _ in names], vals, cols, '+0.00"%"', horizontal=True, label_size=18, vmax=4.8, vmin=0,
          labels=[lab(v, 3 if abs(v) < 0.1 else 2) for v in vals])
text(s, M, CONTENT_Y + 4.55, 8.4, 0.6, 'Same scale for every bar. Text bars are barely visible.', size=18, color=MUTED)
stat_card(s, 9.5, CONTENT_Y + 0.2, 3.2, 2.2, f'{NN90}×', 'neural net with no text, against tf-idf', big_size=54, big_color=ORANGE)
text(s, 9.5, CONTENT_Y + 2.7, 3.2, 2.6,
     ['Neural net: a small network using only the benchmark’s numbers.', 'Adding text makes it worse.'], size=20, color=MUTED)
set_notes(s, 'Speaker 3', 1.5,
          "Here is what does help. Same scale for every bar now. A small neural network on the benchmark's own numbers, past volatility, "
          "size, the VIX and earnings dates, with no text at all, removes about 3.5 percent of the squared error, roughly ninety times "
          "what tf-idf does. In absolute terms the benchmark's R-squared moves from 38.3 to 40.4 percent, so ninety times is a ratio of two "
          "small numbers. Adding text to the network makes it worse; for embeddings it is significantly worse in a head-to-head test, and "
          "the version with the LLM labels is also worse than the network with no text. Our reading is that the network may be picking up "
          "non-text features, such as firm identity or earnings interactions, that the linear benchmark leaves out. That does not rule "
          "out that a different way of using text could work.",
          source='results/p4_nn_gain_vs_r2.csv, p4_nn_tests.csv, p4_text_metrics.csv, p7_llm_metrics.csv; gain vs R2')

# ================================================================================ 11 why so little (Alan's diagram + our reasons)
s = new_slide('Why so little? Likely reasons (our interpretation, not tested)', size=30)
text(s, M, 1.55, W, 0.4, 'News moves prices within days, so by Sunday its effect may already be in last week’s volatility.', size=20,
     italic=True, color=MUTED)
pill(s, 2.2, 2.05, 2.5, 0.5, 'lawsuit headline', fill=TEAL, size=18)
line(s, 3.45, 2.6, 3.45, 3.0, color=TEAL, width=2.5, arrow=True)
text(s, 5.1, 2.12, 2.4, 0.4, 'week W − 1', size=16, bold=True, color=MUTED)
for i, d_ in enumerate(['Mon', 'Tue', 'Wed', 'Thu', 'Fri']):
    pill(s, 2.2 + i * 1.12, 3.05, 1.0, 0.5, d_, fill=LIGHT, color=INK, size=16, bold=False)
polyline(s, [(2.3, 3.95), (2.75, 4.25), (3.2, 3.7), (3.6, 4.35), (4.0, 3.85), (4.5, 4.1), (5.0, 4.0), (5.6, 4.05), (6.2, 4.0), (7.6, 4.02)],
         color=MUTED, width=3)
text(s, 6.0, 3.65, 1.7, 0.35, 'prices swing', size=16, color=MUTED)
line(s, 2.2, 4.55, 7.8, 4.55, color=INK, width=1.5)
text(s, 2.2, 4.62, 5.6, 0.4, 'last week’s realized volatility: already in the benchmark', size=16, bold=True)
line(s, 8.6, 2.1, 8.6, 4.55, color=INK, width=2)
text(s, 8.0, 1.95, 1.6, 0.3, '', size=14)
text(s, 8.75, 2.1, 1.7, 0.35, 'Sunday night', size=16, bold=True)
pill(s, 10.4, 3.05, 2.3, 0.7, 'week W', fill='E8ECF1', color=INK, size=20)
line(s, 7.8, 4.55, 11.55, 4.55, color=INK, width=2)
line(s, 11.55, 4.55, 11.55, 3.8, color=INK, width=2, arrow=True)
text(s, 9.0, 4.62, 3.7, 0.4, 'feeds the forecast', size=16, color=MUTED, align=PP_ALIGN.RIGHT)
cw3 = (W - 2 * 0.3) / 3
reasons = [(f'{100 * R1_OOS:.0f}%', 'The benchmark holds most of it', 'of squared error already removed before any text'),
           (f'{t_max:.1f}', 'Much of the signal is the firm', 'highest t among shuffles with the same vocabulary'),
           ('≤ 5', 'The target is noisy', 'daily returns behind each weekly number')]
for i, (big, head, small) in enumerate(reasons):
    x = M + i * (cw3 + 0.3)
    card(s, x, 5.15, cw3, 1.9)
    text(s, x + 0.25, 5.22, 1.4, 0.8, big, size=34, bold=True, color=TEAL)
    text(s, x + 1.45, 5.3, cw3 - 1.65, 0.7, head, size=18, bold=True)
    text(s, x + 0.25, 6.15, cw3 - 0.5, 0.8, small, size=16, color=MUTED)
set_notes(s, 'Speaker 3', 1.5,
          "Why so little? These are interpretations consistent with the evidence, not tests, and the paper says so. The picture is the "
          "main idea. Suppose a lawsuit headline lands on Tuesday. Prices swing that week, so by Sunday night the effect is already in last "
          "week's realized volatility, which the benchmark has. That fits the evidence: news volume adds nothing and text adds about nothing. "
          "Reason two: firm vocabulary alone reproduces the significance; shuffled text scores a t of almost six, although its gain is not large. "
          "Reason three: weekly volatility from at most five returns is a noisy target. Our power check says a firm-specific effect as small "
          "as 0.005 percent would be detected, but an effect shared across firms in the same week would need to be about 0.06 to 0.11 percent. "
          "Over to Speaker 4 for one exploratory result and the takeaways.",
          source='paper Section 6; results/p3_power_mdg.csv, p4_placebo_R4_rank.csv')

# ================================================================================ 12 shock weeks (ours + Alan's interpretation)
a, b = shock_names[0], shock_names[1]
s = new_slide('Exploratory: after big moves text gains 0.5%, the network far more', size=30)
cd = CategoryChartData()
cd.categories = ['After a big drop\n(bottom 5% prior-week return)', 'After a big move\n(top 5% absolute return)']
cd.add_series('tf-idf', [float(shock[(a, 'R4')]), float(shock[(b, 'R4')])])
cd.add_series('Neural net, no text', [float(shock[(a, 'R10b')]), float(shock[(b, 'R10b')])])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(M), Inches(CONTENT_Y), Inches(8.6), Inches(5.0), cd).chart
ch.has_title = False
ch.has_legend = True
ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
ch.legend.font.size, ch.legend.font.name = Pt(18), FONT
ch.font.name = FONT
pl = ch.plots[0]
pl.gap_width, pl.overlap = 70, -10
for ser, colr in zip(pl.series, [TEAL, ORANGE]):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(colr)
pl.has_data_labels = True
pl.data_labels.number_format, pl.data_labels.number_format_is_linked = '+0.0"%"', False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size, pl.data_labels.font.bold = Pt(18), True
style_axes(ch, False, True, 16)
card(s, 9.3, CONTENT_Y + 0.2, 3.4, 0.9, fill='E8ECF1')
text(s, 9.4, CONTENT_Y + 0.2, 3.2, 0.9, 'Exploratory: groups picked after seeing results', size=16, bold=True, color=INK,
     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, 9.3, CONTENT_Y + 1.4, 3.4, 3.8,
     [f'{int(shock_n[a]):,} and {int(shock_n[b]):,} firm-weeks in the two groups.', 'tf-idf: 1st of 21 on gain (backup slide).',
      'Idea (a hypothesis): after a shock, news may tell a one-off from an ongoing event.', 'Needs a fresh test, chosen in advance.'],
     size=18, color=MUTED)
set_notes(s, 'Speaker 4', 1.25,
          "One exploratory result before we wrap up, and we label it clearly: we chose these weeks after seeing the main results. After a "
          "large drop in the prior week, or a big move of either sign, tf-idf gains about half a percent and ranks first of 21 on gain "
          "against the placebos. That is the one hint that text can matter. A possible story, which is a hypothesis, is that after a shock "
          "past volatility says the stock was jumpy, and only the news says whether the cause is over or still unfolding. But the neural "
          "network gains about ten to fourteen times more in the same weeks, and in the second group the best placebo comes close. We would "
          "pre-specify two shock definitions and test them on a fresh sample.",
          source='results/p6_shock_weeks.csv, p6_shock_weeks_placebo_rank.csv (post hoc)')

# ================================================================================ 13 takeaways (numbered circles from Alan's deck)
s = new_slide('What we learned', dark=True)
pts = [('A strong benchmark leaves little for text to add.', f'It already removes {100 * R1_OOS:.0f}% of the squared error; LLM labels add nothing detectable.'),
       ('tf-idf’s gain is not distinguishable from shuffled text on the usual test.',
        'Ranks 1st of 21 on gain (p about 0.05, the best this design can show) but 3rd on t.'),
       (f'A non-text neural net gains about {NN90}× more than text.', 'Same plain features as the benchmark; adding text to it makes it worse.')]
for i, (head, sub) in enumerate(pts):
    y = 1.5 + i * 1.2
    pill(s, M, y + 0.05, 0.62, 0.62, str(i + 1), fill=ORANGE, size=24, shape=MSO_SHAPE.OVAL)
    text(s, M + 0.95, y, W - 0.95, 0.6, head, size=26, bold=True, color=WHITE)
    text(s, M + 0.95, y + 0.62, W - 0.95, 0.5, sub, size=22, color=SOFT)
text(s, M, 5.15, W, 0.7,
     ['Next: a pre-specified test of the shock-week result on a fresh sample; chronologically consistent LLMs.',
      'Limits: five test years, noisy weekly target, imperfect masking, unvalidated LLM labels, headlines only.'], size=18, color=SOFT)
text(s, M, 5.95, W, 0.9, 'Better model, not more words.', size=40, bold=True, color=WHITE)
text(s, M, 6.7, W, 0.6, 'Questions?', size=28, bold=True, color=ORANGE)
set_notes(s, 'Speaker 4', 1.25,
          "Three sentences. One: a strong benchmark leaves little for text; it already removes 38 percent of the error. Two: tf-idf's gain "
          "is not distinguishable from shuffled text on the usual test, it ranks first on gain but only third on t, and the LLM labels add "
          "nothing detectable. Three: a neural network on the same non-text features gains about ninety times more than text. Next: a "
          "pre-specified test of the shock-week result on a fresh sample, and chronologically consistent language models that avoid "
          "look-ahead. Limits: only five test years, a noisy weekly target, imperfect masking, LLM labels never checked by hand, and "
          "headlines only. Last line, then questions: for short-horizon volatility, getting the benchmark right matters more than reading "
          "the news. Better model, not more words.")

# ================================================================================ backup
# B1 three terms
s = new_slide('Backup: three terms used in the talk')
cw3 = (W - 2 * 0.4) / 3
items = [('Gain', 'The share of the benchmark’s squared forecast error that a method removes.', 'A gain of 0.04% is 4 in 10,000.'),
         ('Placebo', 'Same firm, same words, shuffled across that firm’s own weeks.', 'It keeps the vocabulary and breaks the timing.'),
         ('t-statistic', 'The usual significance test. Above about 1.6 counts as significant at 5%.', 'Higher looks more significant.')]
for i, (head, body, extra) in enumerate(items):
    x = M + i * (cw3 + 0.4)
    card(s, x, CONTENT_Y + 0.2, cw3, 4.5)
    text(s, x + 0.35, CONTENT_Y + 0.55, cw3 - 0.7, 0.8, head, size=36, bold=True, color=TEAL)
    text(s, x + 0.35, CONTENT_Y + 1.6, cw3 - 0.7, 1.8, body, size=24)
    text(s, x + 0.35, CONTENT_Y + 3.5, cw3 - 0.7, 1.0, extra, size=20, color=MUTED)
set_notes(s, '', 0, 'Definitions. Gain is the share of the benchmark squared forecast error a method removes. A placebo shuffles each firm headlines '
          'across that firm own weeks. The t-statistic is the standard significance test; above about 1.6 counts as significant at five percent '
          '(one-sided). Clark-West is the version of the test for nested models; Newey-West corrects for serial correlation in the weekly series.',
          backup=True)

# B2 scorecard
s = new_slide('Backup: scorecard, test years 2019–2023')
rows = [('Benchmark (R1)', 'R1'), ('Dictionary', 'R3'), ('tf-idf', 'R4'), ('tf-idf, elastic net', 'R4en'),
        ('Sentence embeddings', 'R6'), ('All text, no LLM', 'R8noLLM'), ('LLM labels', 'R7'), ('All text + LLM', 'R8'),
        ('Neural net, no text', 'R10b'), ('Neural net + embeddings', 'R10'), ('Neural net + embeddings + LLM', 'R10llm')]
tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(M), Inches(CONTENT_Y), Inches(W), Inches(4.9)).table
for j, hname in enumerate(['Rung', 'Gain vs benchmark with news volume (%)', 'Clark-West t (nested models only)']):
    tbl.cell(0, j).text = hname
no_t = {'R1', 'R10b', 'R10', 'R10llm'}
for i, (nme, key) in enumerate(rows, start=1):
    tbl.cell(i, 0).text = nme
    tbl.cell(i, 1).text = f'{G[key]:+.3f}'
    tbl.cell(i, 2).text = '–' if key in no_t or key not in CWT else f'{CWT[key]:.2f}'
for i in range(len(rows) + 1):
    for j in range(3):
        c = tbl.cell(i, j)
        for p in c.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            for r in p.runs:
                r.font.size, r.font.name, r.font.bold = Pt(15), FONT, (i == 0)
                r.font.color.rgb = rgb(WHITE if i == 0 else INK)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb(INK if i == 0 else (LIGHT if i % 2 == 0 else WHITE))
set_notes(s, '', 0, 'Full pooled scorecard. A dash means the Clark-West test does not apply: R1 is the base, and a network is not nested in '
          'the benchmark, so its gain and the head-to-head test are what matter. Why is R1 above zero? R1 beats R2 by 0.031 percent, so '
          'adding news volume slightly hurts; text methods are judged against R2 because that was fixed before fitting.',
          source='results/metrics.csv, p4_text_metrics.csv, p7_llm_metrics.csv, p4_nn_gain_vs_r2.csv, p8_benchmarks.csv', backup=True)

# B3 gain of the 20 shuffles
s = new_slide('Backup: the same 20 shuffles measured by gain')
strip_chart(s, M, CONTENT_Y, 8.6, 4.2, plac_gain, real_gain, -0.08, 0.05, 0.02, '+0.00"%";-0.00"%";0"%"',
            'Gain vs benchmark (% of squared error)', real_label=f'Real tf-idf: {real_gain:+.3f}% (1st of 21)')
text(s, M, CONTENT_Y + 4.4, 8.6, 0.9, 'Gray: 20 within-firm shuffles (vertical spread is random jitter). Teal: real tf-idf.', size=18, color=MUTED)
stat_card(s, 9.5, CONTENT_Y + 0.2, 3.2, 2.4, f'{ordinal(real_rank_gain)} of 21', f'real tf-idf on gain ({real_gain:+.3f}%)', big_size=40,
          big_color=TEAL)
text(s, 9.5, CONTENT_Y + 2.9, 3.2, 2.4, ['With 20 shuffles the best possible rank is a one-in-21 chance, about p = 0.05.'], size=20, color=MUTED)
set_notes(s, '', 0, 'On gain the real tf-idf is ahead of every shuffle (best shuffle +0.027%), but with 20 shuffles the best possible rank is only '
          'p of about 0.05. On the t-statistic, shown on the main slide, it is third. The gain rank was the pre-specified reporting statistic; '
          'the t rank was added after seeing the placebo t-statistics. The same shuffles run on the LLM labels rank 15th of 21 on gain and 20th on t.',
          source='results/p4_placebo_R4.csv, p7_placebo_R7_rank.csv', backup=True)

# B4 how each model is run (Alan's residual flow and walk-forward bars)
s = new_slide('Backup: how each model is run', size=32)
text(s, M, 1.6, 5.0, 0.8, 'Residual approach: text only explains what R2 misses', size=20, bold=True)
flow = ['1. OLS of y on R2’s features', '2. Take R2’s errors (residuals)', '3. Ridge regression of the residuals on the text block']
for i, f_ in enumerate(flow):
    pill(s, M, 2.5 + i * 0.95, 5.0, 0.62, f_, fill=LIGHT, color=INK, size=17, bold=False)
    if i < 2:
        line(s, M + 2.5, 3.12 + i * 0.95, M + 2.5, 3.45 + i * 0.95, color=MUTED, width=2, arrow=True)
line(s, M + 2.5, 5.07, M + 2.5, 5.4, color=MUTED, width=2, arrow=True)
pill(s, M, 5.45, 5.0, 0.62, 'Forecast = R2 + text correction', fill=INK, size=17)
text(s, 6.4, 1.6, 6.3, 0.5, 'Walk-forward (Gu, Kelly and Xiu)', size=20, bold=True)
ux, ux0 = 0.38, 6.95                               # inches per year, left edge of 2010
for k, yr in enumerate([2019, 2020, 2021, 2022, 2023]):
    y_ = 2.3 + k * 0.5
    text(s, 6.4, y_ + 0.05, 0.6, 0.3, str(yr), size=14, color=MUTED)
    ntr = (yr - 3) - 2010 + 1
    pill(s, ux0, y_, ntr * ux, 0.38, '', fill=GRAY)
    pill(s, ux0 + ntr * ux, y_, 2 * ux, 0.38, '', fill=TEAL)
    pill(s, ux0 + (ntr + 2) * ux, y_, ux, 0.38, '', fill=INK)
for yr in [2010, 2013, 2016, 2019, 2022]:
    text(s, ux0 + (yr - 2010) * ux - 0.2, 4.85, 0.8, 0.3, str(yr), size=14, color=MUTED)
for j, (lab_, col) in enumerate([('train', GRAY), ('tune', TEAL), ('test', INK)]):
    pill(s, 6.95 + j * 1.5, 5.3, 0.25, 0.25, '', fill=col)
    text(s, 7.3 + j * 1.5, 5.28, 1.0, 0.3, lab_, size=14, color=MUTED)
text(s, 6.4, 5.7, 6.3, 1.2, 'Train through Y−3, tune on Y−2 and Y−1, forecast Y. The tuning years are not added back, so each fit ends two to three years before the weeks it forecasts.',
     size=16)
set_notes(s, '', 0, 'If asked how each model is run: OLS of the target on the R2 features, then a ridge regression of the residuals on the text block; '
          'the forecast is R2 plus the text correction. Each test year has its own fit on weeks through Y minus 3, with penalties chosen on Y minus 2 '
          'and Y minus 1 (the Gu-Kelly-Xiu convention); the tuning years are not added back to the fit. The proposal had said to refit each year; a refit '
          'on train plus validation is a natural extension and was not tested.', source='paper Section 3.2; results/tuning_log.csv', backup=True)

# B5 safeguards (Alan's four cards, with the paper's wording)
s = new_slide('Backup: four safeguards, and their limits')
guards = [('Fixed design', 'The headline questions Q1 to Q3 and the design were fixed before any fit (git tag design-freeze). Later additions (benchmarks, masking fix, shock weeks) are logged and labelled.'),
          ('Within-firm placebo', 'Shuffle each firm’s text across its own news weeks (20 times). Keeps the vocabulary, breaks the timing. A good rank shows timing matters, not that it is firm-specific.'),
          ('Look-ahead test', 'Scramble every input after a cutoff and rerun the pipeline. Forecasts dated before it must not move: max change 0. It checks feature timing, not tuning.'),
          ('Power check', 'Smallest gain detected with 80% power: 0.005% (firm-specific), 0.06–0.11% (shared across firms in a week). A lower bound for an idealised signal, not a guarantee.')]
cw2 = (W - 0.4) / 2
for i, (h, bdy) in enumerate(guards):
    x = M + (i % 2) * (cw2 + 0.4)
    y = 1.65 + (i // 2) * 2.7
    card(s, x, y, cw2, 2.45)
    text(s, x + 0.3, y + 0.2, cw2 - 0.6, 0.5, h, size=22, bold=True, color=TEAL)
    text(s, x + 0.3, y + 0.85, cw2 - 0.6, 1.6, bdy, size=17)
set_notes(s, '', 0, 'If asked about leakage and design: the questions and design were fixed before any fit, the look-ahead test scrambles the future, the within-firm '
          'placebo checks timing, and the power check says what could have been detected. Clark-West compares forecast errors of nested models after '
          'correcting for the extra terms. Newey-West corrects the weekly series for serial correlation.',
          source='paper Sections 2-3 and 5; notes/decisions.md', backup=True)

# B6 subsamples
sub = SUB.set_index(['subsample', 'rung'])['gain_vs_r2'] * 100
s = new_slide('Backup: tf-idf helps least in earnings weeks and in 2020')
sel = [('Earnings weeks', 'earnings weeks'), ('2020', '2020'), ('Other weeks', 'other weeks'), ('Excluding 2020', 'excluding 2020')]
vals = [float(sub[(k, 'R4')]) for _, k in sel]
bar_chart(s, M, CONTENT_Y, 8.0, 4.9, [n for n, _ in sel], vals, [RED if v < 0 else TEAL for v in vals], PAD3, horizontal=True,
          label_size=18)
text(s, 9.0, CONTENT_Y + 0.5, 3.7, 2.5, 'Point estimates in two subsamples, not tests that text hurts there.', size=20, color=MUTED)
set_notes(s, '', 0, 'Pre-specified subsamples. These are point estimates. The paper only says text helps least where one would most expect '
          'news to matter, and that is an interpretation. Earnings dates are scheduled and the benchmark flags them, while a shock is a surprise the benchmark '
          'cannot see coming (a hypothesis).', source='results/p6_subsamples.csv (tf-idf, gain vs R2)', backup=True)

# B7 what did tf-idf learn (Alan's slide, our caveats)
s = new_slide('Backup: what did tf-idf learn?')
img = os.path.join(RES, 'figures', 'top_terms_R4_last_fit.png')
iw, ih = Image.open(img).size
pic_w = 7.2
s.shapes.add_picture(img, Inches(M), Inches(1.6), width=Inches(pic_w))
card(s, 8.2, 1.7, 4.5, 1.75)
text(s, 8.45, 1.8, 4.0, 0.4, 'Up: trouble and disruption', size=20, bold=True, color=RED)
text(s, 8.45, 2.25, 4.0, 1.2, 'Trading resumptions after halts, price-target cuts: events still unfolding.', size=17)
card(s, 8.2, 3.6, 4.5, 1.75)
text(s, 8.45, 3.7, 4.0, 0.4, 'Down: deals', size=20, bold=True, color=TEAL)
text(s, 8.45, 4.15, 4.0, 1.2, 'Acquisitions, buyouts, mergers: a takeover target’s price is pinned to the deal price.', size=17)
text(s, 8.2, 5.55, 4.5, 1.5, 'Caveat: some top terms are sources or identity markers (marketwatch, barron, mu, hj). The placebo nets these out only in part.',
     size=16, color=MUTED)
set_notes(s, '', 0, 'The largest tf-idf coefficients in the last refit (test year 2023). Trading resumptions and price-target cuts raise predicted volatility; deals, '
          'acquisitions and store sales lower it. Sources (MarketWatch, Barron) and three firm markers the short-ticker rule leaves unmasked (MU, WM, HJ) also rank high. '
          'The within-firm placebo nets out such identity effects only in part.', source='results/figures/top_terms_R4_last_fit.png; results/p6_top_terms_R4_last_fit.csv',
          backup=True)

# B8 GARCH and HAR detail
s = new_slide('Backup: GARCH and HAR benchmark detail')
cw4 = (W - 3 * 0.3) / 4
cards = [(f'{100 * B.loc["GARCH", "r2_oos"]:.0f}%', 'GARCH(1,1), raw', GRAY),
         (f'{100 * B.loc["GARCHcal", "r2_oos"]:.0f}%', 'GARCH(1,1), calibrated by regression', GRAY),
         (f'{100 * B.loc["HAR", "r2_oos"]:.0f}%', 'HAR-style regression', GRAY),
         (f'{100 * R1_OOS:.0f}%', 'Benchmark', INK)]
for i, (big, small, col) in enumerate(cards):
    stat_card(s, M + i * (cw4 + 0.3), CONTENT_Y + 0.1, cw4, 2.4, big, small, big_color=col if col != GRAY else MUTED, big_size=44,
              small_size=18)
text(s, M, CONTENT_Y + 2.9, W, 2.6,
     ['Out-of-sample R² vs each firm’s average. Raw GARCH forecasts the log of expected variance; the target is the log of realized volatility from at most five returns, so raw GARCH is on a different scale.',
      f'Benchmark plus the GARCH forecast: {G["R2g"]:+.2f}% gain, not significant (t = {CWT["R2g"]:.2f}). tf-idf on that base: {100 * B.loc["R4g", "gain_vs_r2g"]:+.3f}% vs the base.'],
     size=20)
set_notes(s, '', 0, 'If asked whether the benchmark is fair to GARCH: raw GARCH is on a different scale, and calibrated GARCH is recalibrated by a '
          'regression (level and scale) on the training years. GARCH parameters use data through the previous year, fresher than the '
          'benchmark fit. GJR, EGARCH and Student-t variants were not tried. HAR here uses 5, 21 and 252-day windows from daily returns, '
          'not Corsi 1, 5 and 22 days from intraday data. Benchmark plus GARCH gains about ten times what tf-idf gains but is not significant, '
          'while tf-idf is nominally significant: effect size and significance diverge.', source='results/p8_benchmarks.csv', backup=True)

# B9 per-year results and multiple testing
s = new_slide('Backup: results by year, and how many tests')
yrs = ['2019', '2020', '2021', '2022', '2023']
_r4 = TXT[(TXT['rung'] == 'R4') & (TXT['period'].astype(str).isin(yrs))].copy()
_r4['period'] = _r4['period'].astype(str)
r4y = _r4.set_index('period')['gain_vs_r2'] * 100
r10y = NN.loc[[int(y) if str(NN.index.dtype) != 'object' else y for y in yrs], 'R10b'] * 100
tbl = s.shapes.add_table(3, 6, Inches(M), Inches(CONTENT_Y), Inches(W), Inches(1.9)).table
tbl.columns[0].width = Inches(3.6)
for j in range(1, 6):
    tbl.columns[j].width = Inches((W - 3.6) / 5)
for j, hname in enumerate([''] + yrs):
    tbl.cell(0, j).text = hname
tbl.cell(1, 0).text = 'tf-idf gain (%)'
tbl.cell(2, 0).text = 'Neural net, no text (%)'
for j, y in enumerate(yrs, start=1):
    tbl.cell(1, j).text = f'{float(r4y[y]):+.3f}'
    tbl.cell(2, j).text = f'{float(r10y.iloc[j - 1]):+.2f}'
for i in range(3):
    for j in range(6):
        c = tbl.cell(i, j)
        for p in c.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            for r in p.runs:
                r.font.size, r.font.name, r.font.bold = Pt(16), FONT, (i == 0)
                r.font.color.rgb = rgb(WHITE if i == 0 else INK)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb(INK if i == 0 else (LIGHT if i == 2 else WHITE))
text(s, M, CONTENT_Y + 2.4, W, 2.8,
     ['Five test years, one of them the 2020 crash.',
      'With 20 shuffles the best possible rank is 1 of 21, about p = 0.05. No correction for the many methods and subsamples tried.',
      'The shock-week result was chosen after seeing the main results.'], size=20)
set_notes(s, '', 0, 'If asked about only five test years or multiple testing: the placebo rank is a built-in control, no p-value adjustment is applied, '
          'the decisions log lists 15 specifications (four were not run), read as one family, and the shock-week analysis is labelled post hoc.',
          source='results/p4_text_metrics.csv, p4_nn_gain_vs_r2.csv', backup=True)

# B10 LLM design
s = new_slide('Backup: the LLM labelling, design and caveats')
cw4 = (W - 3 * 0.3) / 4
cards = [('343k', 'firm-weeks labelled, 18 features each'), ('$37', 'cost of the full run (Claude Haiku, thinking off)'),
         (f'{n_shrunk} of 5', 'years tuning gave the labels zero weight'), ('42.5%', 'masked firms named in a 200-case probe (upper bound)')]
for i, (big, small) in enumerate(cards):
    stat_card(s, M + i * (cw4 + 0.3), CONTENT_Y + 0.1, cw4, 2.4, big, small, big_color=TEAL if i < 3 else INK, big_size=40, small_size=18)
text(s, M, CONTENT_Y + 2.9, W, 2.4,
     ['Not validated against hand labels. Prompt revised once after a spot check of 2010–2018 pilot answers, so no test-year text entered the prompt.',
      'Look-ahead from the model’s training is expected to inflate a gain, not create a null. Chronologically consistent LLMs are the stated next step.'],
     size=20)
set_notes(s, '', 0, 'If asked about the LLM: closed model that cannot be exactly reproduced; the thinking arm would have cost over the 100 dollar cap; '
          'names-shown run R7u was not run because R7 showed no significant gain. The same placebo on the LLM labels ranks 15th of 21 on gain and 20th on t; '
          'against tf-idf the head-to-head t is minus 0.45.', source='results/p7_llm_gate.csv, p7_llm_pilot.csv, tuning_log.csv', backup=True)

# B11 data and limits
s = new_slide('Backup: data and what we did not test')
cw2 = (W - 0.4) / 2
data_cards = [('Headlines', f'RavenPack Dow Jones, relevance of at least 90, de-duplicated: {macro("NHeadlinesM")} million headlines (headlines only, no article text).'),
              ('Prices and members', f'CRSP daily returns; point-in-time S&P 500 members; delisting returns ignored ({macro("DelistWeeks")} member-weeks).'),
              ('Coverage drift', f'No news in {macro("NoNewsLo")}–{macro("NoNewsHi")} of firm-weeks in 2018–2021 and at most {macro("NoNewsLate")} in 2022–2023.'),
              ('Not tested', 'Economic value of the forecasts; QLIKE loss; EGARCH and GJR; a refit on train plus validation; firm controls in the benchmark.')]
for i, (h, bdy) in enumerate(data_cards):
    x = M + (i % 2) * (cw2 + 0.4)
    y = CONTENT_Y + (i // 2) * 2.5
    card(s, x, y, cw2, 2.25)
    text(s, x + 0.3, y + 0.25, cw2 - 0.6, 0.6, h, size=24, bold=True, color=TEAL)
    text(s, x + 0.3, y + 0.95, cw2 - 0.6, 1.3, bdy, size=19)
set_notes(s, '', 0, 'If asked about data: RavenPack headlines with relevance of at least 90 and de-duplication, CRSP returns, point-in-time S&P 500 '
          'membership. The share of firm-weeks without news fell from 12 to 16 percent in 2018 to 2021 to at most 3 percent in 2022 and 2023. '
          'We did not test the economic value of the forecasts.', source='paper Sections 2 and 7; results/p1_panel_overview.csv', backup=True)

# B12 network detail
s = new_slide('Backup: the neural network in more detail')
cw4 = (W - 3 * 0.3) / 4
cards = [(f'+{100 * (OOS["R10b"] - OOS["R2"]):.1f} pts', f'out-of-sample R², from {100 * OOS["R2"]:.1f}% (benchmark with news volume) to {100 * OOS["R10b"]:.1f}%'),
         (macro('RtenBVsRtwoDM'), 'Diebold-Mariano t vs the benchmark (two-sided)'),
         (f'{earn_nn:+.1f}%', 'gain in earnings weeks (the largest of the subsamples)'),
         ('5 seeds', 'ensemble; hidden layers (64, 32); penalty chosen on validation')]
for i, (big, small) in enumerate(cards):
    stat_card(s, M + i * (cw4 + 0.3), CONTENT_Y + 0.1, cw4, 2.5, big, small, big_color=ORANGE, big_size=34 if i == 0 else 40, small_size=18)
text(s, M, CONTENT_Y + 3.0, W, 2.4,
     ['The net is not nested in the benchmark, so the Clark-West test does not apply; the gain and head-to-head tests are what matter.',
      'The gain may reflect non-text features (firm identity, earnings interactions) rather than non-linearity as such; we did not run those controls.'],
     size=20)
set_notes(s, '', 0, 'If asked about the network: a small scikit-learn network on the benchmark features, 5-seed ensemble, 20 passes, hidden layers chosen on '
          'validation, penalty often at the edge of its grid. It beats the benchmark in every test year and every pre-specified subsample. '
          'We did not test gradient boosting, or economic value. Adding embeddings lowers the gain, consistent with overfitting a fixed 20 passes.',
          source='results/metrics.csv, weekly_losses.csv, p6_subsamples.csv', backup=True)

prs.save(OUT)
print('saved', OUT, 'slides:', len(prs.slides), 'main talk time:', mmss(CUM[0]))
