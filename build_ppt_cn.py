"""Build the Chinese draft deck (6 slides, 16:9)."""

from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

INK    = RGBColor(0x12, 0x26, 0x3A)
GREY   = RGBColor(0x5A, 0x6B, 0x7B)
LIGHT  = RGBColor(0x8A, 0x97, 0xA3)
ACCENT = RGBColor(0xE4, 0x57, 0x2E)
RED    = RGBColor(0xC0, 0x39, 0x2B)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
PALE2  = RGBColor(0xFA, 0xF7, 0xF3)
HAIR   = RGBColor(0xE6, 0xDF, 0xD6)

FONT = 'Microsoft YaHei'


def style_run(run, size, bold=False, color=INK, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = FONT
    rPr = run._r.get_or_add_rPr()
    for tag in ('a:ea', 'a:cs'):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set('typeface', FONT)


def textbox(slide, left, top, width, height):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    return box


def para(tf, first=False, space_after=0, space_before=0, align=PP_ALIGN.LEFT, line=None):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    p.alignment = align
    if line:
        p.line_spacing = line
    return p


def add_line(tf, text, size, bold=False, color=INK, first=False, space_after=0,
             space_before=0, align=PP_ALIGN.LEFT, line=None):
    p = para(tf, first, space_after, space_before, align, line)
    r = p.add_run()
    r.text = text
    style_run(r, size, bold, color)
    return p


def no_shadow(shape):
    """Strip the theme style reference and the effect list so no shadow is drawn."""
    sp = shape._element
    style = sp.find(qn('p:style'))
    if style is not None:
        sp.remove(style)
    spPr = sp.spPr
    for tag in ('a:effectLst', 'a:effectDag'):
        for e in spPr.findall(qn(tag)):
            spPr.remove(e)
    etree.SubElement(spPr, qn('a:effectLst'))


def bar(slide, left, top, width, height, color):
    shape = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    no_shadow(shape)
    return shape


def title_block(slide, text, size=30):
    box = textbox(slide, 0.75, 0.42, 11.85, 0.9)
    add_line(box.text_frame, text, size, bold=True, first=True, line=1.05)
    bar(slide, 0.75, 1.36, 1.35, 0.055, ACCENT)


def footer(slide, num, note=''):
    box = textbox(slide, 0.75, 6.94, 11.0, 0.3)
    add_line(box.text_frame, note, 11, color=LIGHT, first=True)
    numbox = textbox(slide, 12.2, 6.94, 0.4, 0.3)
    add_line(numbox.text_frame, '%02d' % num, 11, color=LIGHT, first=True, align=PP_ALIGN.RIGHT)


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]

# ---------------------------------------------------------------- 1 cover
s = prs.slides.add_slide(blank)
bar(s, 0, 0, 0.22, 7.5, ACCENT)

box = textbox(s, 1.15, 2.05, 9.6, 1.3)
add_line(box.text_frame, '纽约 Airbnb 房源价格研究', 40, bold=True, first=True, line=1.15)

box = textbox(s, 1.15, 3.32, 10.2, 1.0)
add_line(box.text_frame, '什么决定价格 —— 以及一个被藏起来的小市场', 22, color=GREY, first=True)

bar(s, 1.15, 4.30, 2.2, 0.04, ACCENT)

box = textbox(s, 1.15, 4.62, 10.2, 1.3)
tf = box.text_frame
add_line(tf, '48,410 套纽约市房源 · 回归与聚类 · 2019 年数据', 16, color=GREY, first=True, space_after=10)
add_line(tf, '汇报人：____________        2026 年', 16, color=LIGHT)

# ---------------------------------------------------------------- 2 puzzle
s = prs.slides.add_slide(blank)
title_block(s, '同一个城市，价格能差 80 倍')
s.shapes.add_picture('figures/ppt_map.png', Inches(0.72), Inches(1.60), height=Inches(5.15))
box = textbox(s, 6.55, 1.72, 5.95, 4.9)
tf = box.text_frame
add_line(tf, '48,410 套房源，按每晚价格着色', 19, bold=True, first=True, space_after=16)
add_line(tf, '中位数 $105，最低 $10，最高 $799。', 17, color=GREY, space_after=14, line=1.35)
add_line(tf, '曼哈顿整片偏亮，外围整片偏暗 —— 位置确实管用。',
         17, color=GREY, space_after=14, line=1.35)
add_line(tf, '但再看近一点：曼哈顿里也有大量便宜的房源，布鲁克林里也有贵的。位置解释了很大一部分，但没有解释全部。',
         17, color=GREY, space_after=22, line=1.35)
add_line(tf, '那么，剩下的部分由什么决定？', 21, bold=True, color=ACCENT, line=1.3)
footer(s, 2, '数据：NYC Airbnb Open Data 2019')

# ---------------------------------------------------------------- 3 data + baseline
s = prs.slides.add_slide(blank)
title_block(s, '先立一根标尺')
box = textbox(s, 0.75, 1.72, 6.3, 0.4)
add_line(box.text_frame, '清洗：每一步删除都有理由', 15, color=ACCENT, bold=True, first=True)

rows = [('48,895', '全部房源', INK),
        ('− 11', '价格为 0 的记录', GREY),
        ('− 474', '高于 $799（99 分位）的极端值', GREY),
        ('= 48,410', '保留 99.0%', INK)]
top = 2.25
for num, label, color in rows:
    nb = textbox(s, 0.75, top, 2.1, 0.55)
    add_line(nb.text_frame, num, 26, bold=True, color=color, first=True)
    lb = textbox(s, 3.0, top + 0.12, 4.2, 0.5)
    add_line(lb.text_frame, label, 15, color=GREY, first=True)
    top += 0.74

box = textbox(s, 0.75, 5.45, 6.2, 1.1)
add_line(box.text_frame, '另：新增 log 价格变量；reviews_per_month 的 9,827 条缺失填 0。',
         13, color=LIGHT, first=True, line=1.45)

panel = s.shapes.add_shape(1, Inches(7.35), Inches(1.72), Inches(5.15), Inches(4.15))
panel.fill.solid()
panel.fill.fore_color.rgb = PALE2
panel.line.color.rgb = HAIR
panel.line.width = Pt(1)
no_shadow(panel)

box = textbox(s, 7.78, 2.02, 4.35, 3.6)
tf = box.text_frame
add_line(tf, '基线模型', 15, bold=True, color=ACCENT, first=True, space_after=10)
add_line(tf, '永远预测训练集的中位数', 14, color=GREY, space_after=2)
add_line(tf, '$105', 36, bold=True, space_after=8)
add_line(tf, 'MAE $69.11    RMSE $108.32    R² −0.10', 12, color=GREY, space_after=20)
add_line(tf, '任何打不过 69 美元的模型，等于什么都没学到。', 17, bold=True, line=1.35)
footer(s, 3, '75% 训练 / 25% 测试 · 16 个特征')

# ---------------------------------------------------------------- 4 what matters
s = prs.slides.add_slide(blank)
title_block(s, '价格由「租什么」和「在哪」决定')

data = [('模型', 'MAE', 'RMSE', 'R²'),
        ('基线（永远猜中位数）', '69.11', '108.32', '−0.098'),
        ('线性回归 · 直接预测价格', '51.43', '81.69', '0.376'),
        ('线性回归 · log 价格', '47.07', '82.26', '0.367'),
        ('Ridge · log 价格', '47.07', '82.26', '0.367'),
        ('随机森林 · log 价格', '41.96', '73.35', '0.497')]
shape = s.shapes.add_table(len(data), 4, Inches(0.75), Inches(1.82), Inches(7.15), Inches(3.3))
table = shape.table
table.columns[0].width = Inches(3.55)
table.columns[1].width = Inches(1.15)
table.columns[2].width = Inches(1.25)
table.columns[3].width = Inches(1.2)
table.rows[0].height = Inches(0.48)
for i in range(1, len(data)):
    table.rows[i].height = Inches(0.56)

for r, row in enumerate(data):
    for c, value in enumerate(row):
        cell = table.cell(r, c)
        cell.margin_left = Inches(0.12)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        if r == 0:
            cell.fill.fore_color.rgb = INK
            color, bold = WHITE, True
        elif r == len(data) - 1:
            cell.fill.fore_color.rgb = RGBColor(0xFD, 0xED, 0xEC)
            color, bold = RED, True
        else:
            cell.fill.fore_color.rgb = WHITE if r % 2 else PALE2
            color, bold = INK, False
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        run = p.add_run()
        run.text = value
        style_run(run, 14, bold, color)

box = textbox(s, 8.35, 1.88, 4.25, 4.3)
tf = box.text_frame
add_line(tf, '标准化系数（可比）', 15, bold=True, color=ACCENT, first=True, space_after=14)
for big, small in [('+22%', '整套房  vs  合租房'),
                   ('+15%', '距时代广场每远 1 个标准差'),
                   ('≈ 0', '评论数（口碑的代理）')]:
    add_line(tf, big, 27, bold=True, space_after=2)
    add_line(tf, small, 14, color=GREY, space_after=16, line=1.3)

box = textbox(s, 0.75, 5.42, 12.0, 1.2)
tf = box.text_frame
add_line(tf, 'log 变换降低了平均误差，却没有降低 RMSE —— 少数极贵的房源，在反变换时被放大惩罚。',
         16, bold=True, color=RED, first=True, line=1.35)
add_line(tf, '随机森林比线性回归低 9 美元：特征之间在相互作用，关系不是一条直线。',
         14, color=GREY, space_before=6, line=1.3)
footer(s, 4, '测试集 12,103 套')

# ---------------------------------------------------------------- 5 ceiling + twist
s = prs.slides.add_slide(blank)
title_block(s, 'R² 只有 0.50 —— 而且里面藏着另一个市场')

box = textbox(s, 0.75, 1.75, 4.5, 4.3)
tf = box.text_frame
add_line(tf, '一半的方差没被解释。', 18, bold=True, first=True, space_after=8)
add_line(tf, '因为数据里只有房子，没有房子里面：面积、卧室数、装修。',
         14, color=GREY, space_after=22, line=1.35)
add_line(tf, '于是换一个问法：', 18, bold=True, space_after=8)
add_line(tf, '这些房源，是同一个市场吗？', 20, bold=True, color=ACCENT, space_after=14, line=1.35)
add_line(tf, 'K-means · 7 个特征 · 不含价格 · 轮廓平台区取 6 群', 13, color=GREY, line=1.4)

s.shapes.add_picture('figures/ppt_fig9.png', Inches(5.45), Inches(1.70), height=Inches(4.15))
box = textbox(s, 0.75, 6.02, 12.1, 0.85)
tf = box.text_frame
add_line(tf, '群 0–4 的中位价在 $70–$132，基本就是「房型 × 距离」的排列。群 5 不一样：559 套，99.6% 在曼哈顿，最短住 29 晚，中位价 $252 —— 那是月租，不是日租。',
         14, color=INK, first=True, line=1.4)
footer(s, 5, '聚类时未使用价格变量')

# ---------------------------------------------------------------- 6 takeaway
s = prs.slides.add_slide(blank)
title_block(s, '三句话')
items = [('01', '价格由「租什么」和「在哪」决定，不由口碑决定。'),
         ('02', '关系不是线性的 —— 树模型比线性模型低 9 美元。'),
         ('03', '「平均房源」并不存在：每 87 套里就有 1 套不是日租房。')]
top = 1.95
for num, text in items:
    box = textbox(s, 0.78, top, 11.8, 0.75)
    p = box.text_frame.paragraphs[0]
    p.line_spacing = 1.3
    r1 = p.add_run()
    r1.text = num + '   '
    style_run(r1, 22, True, ACCENT)
    r2 = p.add_run()
    r2.text = text
    style_run(r2, 20, False, INK)
    top += 1.0

bar(s, 0.75, 5.08, 11.8, 0.02, HAIR)

box = textbox(s, 0.75, 5.28, 11.8, 1.5)
tf = box.text_frame
add_line(tf, '局限：这些是挂牌价，不是成交价 · 2019 年快照，早于 2023 年短租新规 · 缺少室内信息',
         14, color=GREY, first=True, space_after=12)
add_line(tf, 'github.com/xcx9375-tech/nyc-airbnb-price-analysis', 14, bold=True)
footer(s, 6)

# ---------------------------------------------------------------- notes
notes = [
    '开场（10 秒）：这是纽约 2019 年的 Airbnb 数据，四万八千套房源，一个城市，一个问题：什么决定一晚的价格。',
    '谜题（45 秒）：先说这张图。按价格着色，曼哈顿整片偏亮，外围偏暗——位置确实管用。但再看近一点：曼哈顿里也有大量便宜的房源，布鲁克林里也有贵的。位置解释了很大一部分，但没有解释全部。所以，剩下的部分由什么决定？',
    '数据与标尺（40 秒）：4.9 万条原始数据，删了 485 行——11 条价格为零，474 条超过 799 美元。剩 48,410 条。然后先做一个最笨的模型：永远猜中位数，得 69 美元。这是及格线。',
    '结果（60 秒）：线性回归 51，log 价格 47，随机森林 42，R² 0.50。两点：log 降了 MAE 但没降 RMSE，因为反变换会放大贵房源的误差；森林比直线好 9 美元，说明特征在互相作用。标准化之后：整套房 +22%，离时代广场每近一个标准差 +15%，评论数几乎没有影响。',
    '天花板与反转（70 秒）：R² 只有 0.50，因为数据里有房子，没有房子里面。于是换个问法：这是同一个市场吗？K-means 六个群，前五个按房型和距离排得整整齐齐，第六个是 559 套曼哈顿月租房，最短住 29 天，中位价 252。它不是日租房。',
    '收尾（35 秒）：三句话。价格由租什么和在哪决定，不由口碑；关系非线性，所以树比线好；平均房源不存在。局限三条，代码和数据在 GitHub。',
]
for slide, note in zip(prs.slides, notes):
    slide.notes_slide.notes_text_frame.text = note

prs.save('PPT草案-中文.pptx')
print('saved PPT草案-中文.pptx with', len(prs.slides), 'slides')