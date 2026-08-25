"""
Build the progress presentation as an editable .pptx.

Written as PowerPoint rather than a web page on purpose: Canva imports .pptx
with the text boxes still editable, whereas it flattens PDF into images and
cannot take HTML at all. Diagrams are built from native PowerPoint shapes for
the same reason - they survive the import as movable objects instead of
becoming a picture that can only be replaced.

Charts come from slides_figures.py, which reads results_metrics.csv, so every
number on a slide traces back to the same episodes as the thesis tables.

Budget: 10 minutes including questions, so 9 content slides and 4 backup
slides placed after the end for the Q&A.

    py slides_figures.py && py slides_build.py
"""
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

OUT = "progress_presentation.pptx"
FONT = "Leelawadee UI"

INK = RGBColor(0x0B, 0x0B, 0x0B)
INK2 = RGBColor(0x52, 0x51, 0x4E)
MUTED = RGBColor(0x89, 0x87, 0x81)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
BLUE_L = RGBColor(0xE8, 0xF1, 0xFC)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
RULE = RGBColor(0xE1, 0xE0, 0xD9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)      # 16:9
M = Inches(0.75)                         # side margin


def textbox(slide, x, y, w, h, text, size=18, color=INK, bold=False,
            align=PP_ALIGN.LEFT, space_after=8, line=1.25):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = text.split("\n") if isinstance(text, str) else text
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        p.line_spacing = line
        run = p.add_run()
        run.text = ln
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = FONT
    return tb


def bullets(slide, x, y, w, h, items, size=17, gap=11):
    """items: list of (text, bold, color) or plain strings."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        text, bold, color = it if isinstance(it, tuple) else (it, False, INK2)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.3
        run = p.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = FONT
    return tb


def slide_frame(prs, title, kicker=None, number=None):
    """Every content slide: a kicker, a title, a hairline, a page number."""
    s = prs.slides.add_slide(prs.slide_layouts[6])   # blank
    y = Inches(0.55)
    if kicker:
        textbox(s, M, y, W - 2 * M, Inches(0.3), kicker, size=13,
                color=BLUE, bold=True)
        y += Inches(0.36)
    textbox(s, M, y, W - 2 * M, Inches(0.6), title, size=30, bold=True, color=INK)
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, y + Inches(0.72),
                            W - 2 * M, Pt(1.2))
    ln.fill.solid()
    ln.fill.fore_color.rgb = RULE
    ln.line.fill.background()
    ln.shadow.inherit = False
    if number is not None:
        textbox(s, W - Inches(1.4), H - Inches(0.62), Inches(0.7), Inches(0.3),
                str(number), size=12, color=MUTED, align=PP_ALIGN.RIGHT)
    return s, y + Inches(1.05)


def box(slide, x, y, w, h, text, fill=BLUE_L, edge=BLUE, size=13,
        color=INK, bold=False):
    """A rounded box for the flow diagrams - a native shape, so it stays
    editable after the Canva import."""
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = edge
    sh.line.width = Pt(1.0)
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.06)
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 1.15
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = FONT
    return sh


def arrow(slide, x, y, w):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, y, w, Inches(0.16))
    a.fill.solid()
    a.fill.fore_color.rgb = MUTED
    a.line.fill.background()
    a.shadow.inherit = False
    return a


def stat(slide, x, y, w, value, label):
    """A number that has to land, with its caption under it."""
    textbox(slide, x, y, w, Inches(0.62), value, size=40, bold=True,
            color=BLUE, align=PP_ALIGN.CENTER, space_after=0)
    textbox(slide, x, y + Inches(0.66), w, Inches(0.5), label, size=13,
            color=INK2, align=PP_ALIGN.CENTER, space_after=0)


def picture(slide, path, y, height=None, width=None):
    """Centred image."""
    if not os.path.exists(path):
        raise SystemExit(f"missing figure {path} - run: py slides_figures.py")
    if height:
        pic = slide.shapes.add_picture(path, 0, y, height=height)
    else:
        pic = slide.shapes.add_picture(path, 0, y, width=width)
    pic.left = int((W - pic.width) / 2)
    return pic


# ---------------------------------------------------------------------------

def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    n = 0

    # ---------- 1. cover placeholder ----------
    s = prs.slides.add_slide(prs.slide_layouts[6])
    textbox(s, M, Inches(2.3), W - 2 * M, Inches(1.2),
            "การควบคุมสัญญาณไฟจราจรแบบปรับตัวได้\nด้วยการเรียนรู้เสริมกำลังแบบหลายเอเจนต์",
            size=36, bold=True, color=INK, line=1.25)
    textbox(s, M, Inches(3.9), W - 2 * M, Inches(0.5),
            "Multi-Agent Reinforcement Learning for Adaptive Traffic Signal Control",
            size=17, color=INK2)
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, Inches(4.6), Inches(1.6), Pt(3))
    ln.fill.solid(); ln.fill.fore_color.rgb = BLUE
    ln.line.fill.background(); ln.shadow.inherit = False
    textbox(s, M, Inches(5.0), W - 2 * M, Inches(1.0),
            "รายงานความก้าวหน้า\n[ ชื่อ · อาจารย์ที่ปรึกษา · สาขา · วันที่ ]",
            size=15, color=MUTED)

    # ---------- 2. problem ----------
    n += 1
    s, y = slide_frame(prs, "ทำไมวิธีเดิมแก้ปัญหานี้ไม่ได้",
                       "หลักการและเหตุผล", n)
    textbox(s, M, y, W - 2 * M, Inches(0.5),
            "ไฟจราจรในพื้นที่ศึกษาใช้แผนเวลาคงที่ แต่ความต้องการเดินทางช่วงเย็นสูงกว่าช่วงเที่ยงถึง 1.7 เท่า",
            size=17, color=INK2)
    y += Inches(0.72)
    items = [
        ("1. ใช้ AI ตัวเดียวคุมทั้งเมืองไม่ได้", True, INK),
        ("10 แยก แยกละ 2 ทางเลือก = ความเป็นไปได้ 2¹⁰ = 1,024 แบบต่อการตัดสินใจหนึ่งครั้ง "
         "และต้องมีศูนย์กลางที่เห็นข้อมูลทุกแยกพร้อมกันแบบทันที ซึ่งระบบจริงไม่มี", False, INK2),
        ("2. ให้แต่ละแยกเรียนรู้แยกกันเฉยๆ ก็ไม่ได้", True, INK),
        ("ทุกแยกเรียนรู้ไปพร้อมกัน สภาพแวดล้อมของแยกหนึ่งจึงเปลี่ยนตลอดเพราะแยกอื่นกำลังเปลี่ยนพฤติกรรม "
         "(non-stationarity) และไม่มีกลไกให้ประสานงานกัน", False, INK2),
        ("3. ให้รางวัลรวมทั้งเครือข่ายก็ไม่ได้", True, INK),
        ("ตัวเลขเดียวบอกไม่ได้ว่าแยกไหนทำดี — ปัญหา credit assignment "
         "ในการทดลองนี้ทำให้ผลแย่ลง 270 คะแนน", False, INK2),
        ("4. ข้อจำกัดจากการนำไปใช้จริง", True, ORANGE),
        ("ตู้ควบคุมไฟติดตั้งแยกใครแยกมัน “สมองก้อนเดียวสั่งทุกแยก” จึงไม่ใช่คำตอบที่นำไปติดตั้งได้",
         False, INK2),
    ]
    bullets(s, M, y, W - 2 * M, Inches(3.6), items, size=15, gap=7)

    # ---------- 3. theory ----------
    n += 1
    s, y = slide_frame(prs, "ทฤษฎีที่ใช้ : CTDE", "หลักการและเหตุผล", n)
    textbox(s, M, y, W - 2 * M, Inches(0.4),
            "Centralized Training, Decentralized Execution — เทรนโดยเห็นภาพรวม แต่ตอนใช้งานแต่ละแยกตัดสินใจเอง",
            size=16, color=INK2)
    y += Inches(0.62)

    colw = (W - 2 * M - Inches(0.5)) / 2
    box(s, M, y, colw, Inches(1.05),
        "ตอนเทรน\ncritic เห็นสถานะทั้งเครือข่าย 73 มิติ", fill=BLUE_L, edge=BLUE,
        size=15, bold=True)
    box(s, M + colw + Inches(0.5), y, colw, Inches(1.05),
        "ตอนใช้งานจริง\nแต่ละแยกเห็นแค่ข้อมูลของตัวเอง 13 ตัว", fill=WHITE, edge=MUTED,
        size=15, bold=True)
    y += Inches(1.35)

    rows = [
        ("แก้ข้อ 1 — ไม่ต้องมีศูนย์กลาง", "critic ถูกทิ้งหลังเทรนเสร็จ เหลือแต่สมองของแต่ละแยก"),
        ("แก้ข้อ 2 — non-stationarity", "critic เห็นภาพรวมตอนเทรน จึงประเมินค่าการกระทำได้ถูกต้อง"),
        ("แก้ข้อ 4 — สมองก้อนเดียว", "ใช้โครงข่ายแยกกัน 10 ชุด ไม่แชร์น้ำหนักกันเลย"),
        ("แก้ข้อ 3 — credit assignment", "เพิ่มตระกูล value decomposition (VDN / QMIX) มาเปรียบเทียบ"),
    ]
    for i, (k, v) in enumerate(rows):
        yy = y + Inches(0.62) * i
        textbox(s, M, yy, Inches(3.5), Inches(0.4), k, size=15, bold=True, color=INK)
        textbox(s, M + Inches(3.7), yy, W - 2 * M - Inches(3.7), Inches(0.4), v,
                size=15, color=INK2)

    # ---------- 4. pipeline ----------
    n += 1
    s, y = slide_frame(prs, "ภาพรวมระบบ", "การดำเนินวิจัย", n)

    bw, bh, gap = Inches(2.25), Inches(0.95), Inches(0.42)
    textbox(s, M, y, Inches(3), Inches(0.3), "ข้อมูล", size=13, bold=True, color=MUTED)
    yy = y + Inches(0.34)
    data_row = ["แผนที่จริง\nOpenStreetMap", "แปลงเป็นเครือข่าย\nSUMO 10 แยก",
                "นับรถจริง\n2 แยก", "สร้างเส้นทาง\n3 ช่วงเวลา"]
    for i, t in enumerate(data_row):
        x = M + i * (bw + gap)
        box(s, x, yy, bw, bh, t, fill=WHITE, edge=MUTED, size=13)
        if i < len(data_row) - 1:
            arrow(s, x + bw + Inches(0.08), yy + bh / 2 - Inches(0.08),
                  gap - Inches(0.16))

    yy += bh + Inches(0.55)
    textbox(s, M, yy, Inches(3), Inches(0.3), "โมเดลและการประเมิน", size=13,
            bold=True, color=MUTED)
    yy += Inches(0.34)
    model_row = ["สภาพแวดล้อม MARL\nตัดสินใจทุก 15 วินาที",
                 "เทรน 3 ตระกูล\nเปรียบเทียบกัน",
                 "ประเมิน 216 episode\n8 seed + ทดสอบสถิติ",
                 "นำไปใช้จริง\n10 process แยกกัน"]
    for i, t in enumerate(model_row):
        x = M + i * (bw + gap)
        fill = BLUE_L if i == len(model_row) - 1 else WHITE
        edge = BLUE if i == len(model_row) - 1 else MUTED
        box(s, x, yy, bw, bh, t, fill=fill, edge=edge, size=13)
        if i < len(model_row) - 1:
            arrow(s, x + bw + Inches(0.08), yy + bh / 2 - Inches(0.08),
                  gap - Inches(0.16))

    yy += bh + Inches(0.5)
    textbox(s, M, yy, W - 2 * M, Inches(0.4),
            "เส้นทางทั้งหมดผ่านการตรวจสอบว่าขับได้จริงในเครือข่าย และทุกวิธีถูกวัดด้วยโค้ดชุดเดียวกัน "
            "บนสภาพจราจรชุดเดียวกัน", size=14, color=INK2)

    # ---------- 5. agent ----------
    n += 1
    s, y = slide_frame(prs, "แต่ละแยกตัดสินใจอย่างไร", "การดำเนินวิจัย", n)

    colw = (W - 2 * M - Inches(0.6)) / 3
    box(s, M, y, colw, Inches(0.5), "สิ่งที่เห็น (input)", fill=BLUE_L, edge=BLUE,
        size=14, bold=True)
    box(s, M + colw + Inches(0.3), y, colw, Inches(0.5), "สิ่งที่สั่งได้ (output)",
        fill=BLUE_L, edge=BLUE, size=14, bold=True)
    box(s, M + 2 * (colw + Inches(0.3)), y, colw, Inches(0.5), "กติกาความปลอดภัย",
        fill=BLUE_L, edge=BLUE, size=14, bold=True)
    yy = y + Inches(0.68)

    bullets(s, M, yy, colw, Inches(2.6), [
        ("เวกเตอร์ 13 ตัวเลข", True, INK),
        "5 ช่อง — จำนวนรถที่หยุดในแต่ละเลนของตัวเอง",
        "2 ช่อง — เฟสไฟปัจจุบัน และเวลาตั้งแต่เปลี่ยน",
        "6 ช่อง — สภาพของแยกข้างเคียง 2 แยก",
        ("ทั้งหมดเป็นข้อมูลท้องถิ่น ไม่มีข้อมูลระดับเมือง", False, BLUE),
    ], size=13.5, gap=6)

    bullets(s, M + colw + Inches(0.3), yy, colw, Inches(2.6), [
        ("2 ทางเลือกเท่านั้น", True, INK),
        "0 = ต่อไฟเขียวเดิม",
        "1 = ไปเฟสเขียวถัดไป (ผ่านไฟเหลืองของแยกนั้นเอง)",
        ("โมเดลไม่ได้เขียนสีไฟเอง จึงสร้างจังหวะที่ผิดกฎไม่ได้", False, BLUE),
    ], size=13.5, gap=6)

    bullets(s, M + 2 * (colw + Inches(0.3)), yy, colw, Inches(2.6), [
        ("บังคับจากนอกโมเดล", True, INK),
        "ไฟเขียวขั้นต่ำ 10 วินาที",
        "ไฟเหลือง 5 วินาที",
        "เขียวเกิน 60 วินาที บังคับเปลี่ยนเอง",
        ("โมเดลข้ามกติกาเหล่านี้ไม่ได้ ไม่ว่าจะสั่งอะไร", False, BLUE),
    ], size=13.5, gap=6)

    yy += Inches(2.75)
    textbox(s, M, yy, W - 2 * M, Inches(0.4),
            "ขนาดโมเดลต่อหนึ่งแยก : 18,562 พารามิเตอร์ · ไฟล์ 75 KB · "
            "เล็กพอที่จะรันบนคอมพิวเตอร์ฝังตัวราคาหลักพัน", size=14, color=INK2)

    # ---------- 6. method comparison ----------
    n += 1
    s, y = slide_frame(prs, "เปรียบเทียบ 3 ตระกูล และวิธีวัดผล", "การดำเนินวิจัย", n)

    hdr = ["ตระกูล", "กลไกประสานงาน", "แยกกันได้จริง?"]
    data = [
        ["Independent learners\n(IPPO / IA2C)", "ไม่มี — และแชร์สมองก้อนเดียว", "ไม่ได้"],
        ["Policy-gradient CTDE\n(MAPPO)", "critic เห็นสถานะรวมตอนเทรน", "ได้"],
        ["Value decomposition\n(VDN / QMIX)", "รางวัลรวม + mixer ที่แยกส่วนได้", "ได้"],
    ]
    tw = W - 2 * M
    tbl = s.shapes.add_table(4, 3, M, y, tw, Inches(2.3)).table
    tbl.columns[0].width = int(tw * 0.30)
    tbl.columns[1].width = int(tw * 0.45)
    tbl.columns[2].width = int(tw * 0.25)
    for j, h in enumerate(hdr):
        c = tbl.cell(0, j)
        c.text = h
        for p in c.text_frame.paragraphs:
            for r in p.runs:
                r.font.size, r.font.bold, r.font.name = Pt(14), True, FONT
                r.font.color.rgb = WHITE
        c.fill.solid(); c.fill.fore_color.rgb = BLUE
    for i, row in enumerate(data, start=1):
        for j, v in enumerate(row):
            c = tbl.cell(i, j)
            c.text = v
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.name = Pt(13.5), FONT
                    r.font.color.rgb = INK if j == 0 else INK2
                    if j == 2:
                        r.font.bold = True
                        r.font.color.rgb = ORANGE if v == "ไม่ได้" else BLUE
            c.fill.solid(); c.fill.fore_color.rgb = WHITE

    yy = y + Inches(2.55)
    textbox(s, M, yy, W - 2 * M, Inches(0.3), "วิธีวัดผลให้เชื่อถือได้",
            size=15, bold=True, color=INK)
    bullets(s, M, yy + Inches(0.38), W - 2 * M, Inches(1.6), [
        "แยก seed ที่ใช้เลือกโมเดล ออกจาก seed ที่ใช้รายงานผล — ไม่เลือกโมเดลบนข้อมูลทดสอบ",
        "ทุกวิธีเจอสภาพจราจรชุดเดียวกันเป๊ะ 24 episode (3 ช่วงเวลา × 8 seed) จึงทดสอบแบบจับคู่ได้",
        "ใช้ permutation test ไม่ต้องสมมติการแจกแจง และปรับค่า p ด้วย Holm-Bonferroni",
        ("มีตัวควบคุมที่ไม่ใช่ AI 2 ตัวเป็นเส้นวัด — ไฟตายตัว และ สลับตลอด 15 วินาที", False, BLUE),
    ], size=14, gap=7)

    # ---------- 7. main results ----------
    n += 1
    s, y = slide_frame(prs, "ผลการเปรียบเทียบ", "ความคืบหน้า", n)
    picture(s, "fig_results.png", y + Inches(0.05), width=Inches(11.6))
    yy = H - Inches(1.35)
    for i, (v, l) in enumerate([("−45%", "เวลาเดินทางบนถนนสายหลัก"),
                                ("−30%", "ความล่าช้ารวม"),
                                ("−27%", "รถที่ยังค้างในระบบ"),
                                ("7 / 8", "เมตริกที่ดีกว่าไฟตายตัว\nอย่างมีนัยสำคัญ")]):
        stat(s, M + i * ((W - 2 * M) / 4), yy, (W - 2 * M) / 4, v, l)

    # ---------- 8. the one-brain answer ----------
    n += 1
    s, y = slide_frame(prs, "คำตอบต่อประเด็น “สมองก้อนเดียวเป็น multi-agent ได้อย่างไร”",
                       "ความคืบหน้า", n)
    picture(s, "fig_onebrain.png", y, width=Inches(10.6))
    textbox(s, M, H - Inches(1.32), W - 2 * M, Inches(0.9),
            "โมเดลที่ใช้สมองก้อนเดียวแชร์ทุกแยก ทั้ง MAPPO และ IA2C "
            "วัดแล้ว “แยกไม่ออก” จากตัวควบคุมที่สลับไฟทุก 15 วินาทีโดยไม่ดูสภาพจราจรเลย\n"
            "ส่วนแบบ 10 สมองแยกกัน เร็วกว่าตัวควบคุมเดียวกันนั้น 275 วินาที "
            "— นี่คือหลักฐานเชิงสถิติว่าการแยกสมองมีผลจริง",
            size=15, color=INK2, line=1.35)

    # ---------- 9. deployment ----------
    n += 1
    s, y = slide_frame(prs, "นำไปใช้จริง : ระบบกระจายศูนย์ 10 ตัวควบคุม",
                       "ความคืบหน้า", n)
    bullets(s, M, y, Inches(5.5), Inches(3.2), [
        ("แต่ละแยกเป็นโปรเซสของตัวเอง", True, INK),
        "โหลดเฉพาะไฟล์โมเดลของแยกตัวเอง 75 KB เข้าถึงน้ำหนักของแยกอื่นไม่ได้เลย",
        "คุยกับแยกข้างเคียงโดยตรง ส่งแค่ 3 ตัวเลข ทุก 15 วินาที ไม่ผ่านศูนย์กลาง",
        ("ตรวจสอบแล้วว่าเทียบเท่าของเดิมทุกหลักทศนิยม", True, INK),
        "รันแบบกระจาย ได้ผลต่างจากโค้ดเดิมเท่ากับ 0.0 พอดี",
        ("ล้มเหลวแล้วไม่พังทั้งระบบ", True, INK),
        "แยกที่ตัวควบคุมตาย จะกลับไปใช้ไฟตายตัวเองภายใน 1 รอบ แยกอื่นทำงานต่อ",
    ], size=14, gap=7)
    pic = s.shapes.add_picture("fig_robustness.png", Inches(6.5), y + Inches(0.25),
                               width=Inches(6.2))
    textbox(s, Inches(6.5), H - Inches(1.15), Inches(6.2), Inches(0.6),
            "จุดสำคัญ : ปลายทั้งสองด้านตรงกับผลที่รายงานไว้แล้ว — ครบ 10 ตัวคือ MAPPO อิสระ "
            "และตายหมดคือไฟตายตัว", size=13, color=INK2, line=1.3)

    # ---------- 10. progress ----------
    n += 1
    s, y = slide_frame(prs, "ความคืบหน้าและงานที่เหลือ", "ความคืบหน้า", n)
    stat(s, M, y, Inches(2.6), "80%", "ความคืบหน้าโดยรวม")

    parts = [("สภาพแวดล้อมจำลอง + ข้อมูลจราจรจริง", "เสร็จ"),
             ("เปรียบเทียบ 3 ตระกูล MARL", "เสร็จ"),
             ("การทดสอบทางสถิติ 8 seed", "เสร็จ"),
             ("ระบบนำไปใช้แบบกระจายศูนย์", "เสร็จ"),
             ("ปรับจูนโมเดลที่ดีที่สุด", "กำลังทำ"),
             ("การทดลองความทนทานเต็มชุด", "กำลังทำ"),
             ("เรียบเรียงเล่มปริญญานิพนธ์", "เหลือ")]
    for i, (k, v) in enumerate(parts):
        yy = y + Inches(0.45) * i
        col = BLUE if v == "เสร็จ" else (ORANGE if v == "กำลังทำ" else MUTED)
        textbox(s, Inches(3.6), yy, Inches(6.2), Inches(0.35), k, size=14.5, color=INK)
        textbox(s, Inches(10.1), yy, Inches(2.4), Inches(0.35), v, size=14.5,
                bold=True, color=col)

    yy = y + Inches(3.4)
    textbox(s, M, yy, W - 2 * M, Inches(0.3), "งานที่เหลือ", size=15, bold=True, color=INK)
    bullets(s, M, yy + Inches(0.38), W - 2 * M, Inches(1.4), [
        "ปรับน้ำหนักในฟังก์ชันรางวัล เพื่อลดผลกระทบต่อถนนสายรอง (รายละเอียดในสไลด์สำรอง)",
        "ทดลองความทนทาน : ตัวควบคุมตายกี่ตัวจึงจะแย่กว่าไฟจราจรแบบเดิม",
        "รัน VDN / QMIX ให้ได้งบการเทรนเท่ากับ MAPPO เพื่อปิดประเด็นความเป็นธรรม",
    ], size=14, gap=7)

    # ---------- backup ----------
    b = 0
    b += 1
    s, y = slide_frame(prs, "การแบ่งเครดิตช่วยกู้รางวัลรวมได้จริง", f"สไลด์สำรอง {b}")
    bullets(s, M, y, W - 2 * M, Inches(3.5), [
        ("VDN กับ MAPPO(team) ใช้ฟังก์ชันรางวัลเดียวกันเป๊ะ ต่างกันแค่วิธีแบ่งเครดิต", True, INK),
        "MAPPO ที่ใช้รางวัลรวม  −1,049      VDN  −841      ต่างกัน 207 คะแนน",
        "ช่องว่างระหว่างรางวัลรวมกับรางวัลรายแยกคือ 270 คะแนน — VDN กู้กลับมาได้ 77%",
        ("QMIX ที่ซับซ้อนกว่า ไม่ชนะ VDN ที่บวกกันเฉยๆ", True, INK),
        "QMIX มี mixer 37,121 พารามิเตอร์ ปรับน้ำหนักตามสภาพจราจรได้ ส่วน VDN บวกตรงๆ ไม่มีพารามิเตอร์เลย",
        ("แปลว่า ค่าของทีมในเครือข่ายนี้บวกกันตรงๆ ได้พอดีอยู่แล้ว "
         "เป็นข้อสรุปเชิงโครงสร้างของปัญหา ไม่ใช่แค่ QMIX แพ้", False, BLUE),
    ], size=15, gap=9)

    b += 1
    s, y = slide_frame(prs, "ต้นทุนที่ค้นพบ และยังไม่ได้แก้", f"สไลด์สำรอง {b}")
    bullets(s, M, y, W - 2 * M, Inches(3.5), [
        ("ทุกวิธี รวมทั้งวิธีที่ชนะ แย่กว่าไฟตายตัวอย่างมีนัยสำคัญ "
         "ในเรื่องจำนวนครั้งที่รถต้องหยุด เมื่อนับทั้งเครือข่าย", True, ORANGE),
        "ไฟตายตัว 5.7 ครั้ง/คัน   ส่วน MAPPO อิสระ 7.1 ครั้ง/คัน",
        ("แต่บนถนนสายหลัก กลับลดลงเกือบครึ่ง : 11.5 → 7.8 ครั้ง/คัน", True, INK),
        "โมเดลกำลังแลกความลื่นไหลของถนนสายหลัก ด้วยการหยุดของถนนสายรอง "
        "ซึ่งเป็นพฤติกรรมที่สมเหตุสมผลกับฟังก์ชันรางวัลที่ออกแบบไว้",
        ("ถ้าดูแค่รางวัลหรือความล่าช้ารวม จะมองไม่เห็นเรื่องนี้เลย "
         "เห็นเพราะวัดทั้งระดับถนนสายหลักและระดับเครือข่าย", False, BLUE),
        ("แผนแก้ : เพิ่มเทอมโทษการหยุด แล้ววัดเป็นเส้นโค้งได้-เสีย", True, INK),
    ], size=15, gap=9)

    b += 1
    s, y = slide_frame(prs, "ข้อผิดพลาดที่ตรวจพบและแก้ไข", f"สไลด์สำรอง {b}")
    bullets(s, M, y, W - 2 * M, Inches(3.6), [
        ("1. ลำดับเลนไม่คงที่ระหว่างโปรเซส", True, INK),
        "Python สุ่มลำดับ hash ของสตริงใหม่ทุกครั้งที่รัน ทำให้ฟีเจอร์คิวสลับช่องกันในแต่ละโปรเซส "
        "ผลการทดลองก่อนหน้านั้นใช้ไม่ได้ทั้งหมด",
        ("2. เส้นทางที่ขับไม่ได้จริง 61 เส้นทางต่อสถานการณ์", True, INK),
        "รถวิ่งไปถึงจุดที่ต้องเลี้ยวในทิศที่เครือข่ายไม่มี แล้วจอดค้างถาวร ปิดกั้นเลนทั้งเลนแม้ไฟเขียว "
        "ทำให้ความล่าช้าสูงเกินจริงประมาณ 16%",
        ("3. ตรวจพบภาวะนโยบายยุบตัว", True, INK),
        "บางอัลกอริทึมได้คะแนนดูดี แต่จริงๆ สลับไฟทุก 15 วินาทีโดยไม่อ่านสภาพจราจรเลย "
        "จึงเพิ่มตัวควบคุม “สลับตลอด” เข้ามาเป็นเส้นวัด",
        ("หลังแก้ทั้งหมด ลำดับผลของทุกวิธีไม่เปลี่ยน ซึ่งเป็นหลักฐานว่าข้อสรุปมั่นคง", False, BLUE),
    ], size=14.5, gap=8)

    b += 1
    s, y = slide_frame(prs, "รายละเอียดข้อมูลนำเข้า 13 ตัว", f"สไลด์สำรอง {b}")
    tw = W - 2 * M
    tbl = s.shapes.add_table(5, 3, M, y, tw, Inches(2.6)).table
    tbl.columns[0].width = int(tw * 0.16)
    tbl.columns[1].width = int(tw * 0.42)
    tbl.columns[2].width = int(tw * 0.42)
    for j, h in enumerate(["ช่อง", "ความหมาย", "ในระบบจริงมาจากไหน"]):
        c = tbl.cell(0, j); c.text = h
        for p in c.text_frame.paragraphs:
            for r in p.runs:
                r.font.size, r.font.bold, r.font.name = Pt(14), True, FONT
                r.font.color.rgb = WHITE
        c.fill.solid(); c.fill.fore_color.rgb = BLUE
    body = [["0 – 4", "จำนวนรถที่หยุดนิ่งในแต่ละเลนขาเข้า หารด้วย 20",
             "เครื่องตรวจจับรถต่อเลน (loop / กล้อง / เรดาร์)"],
            ["5", "เฟสไฟเขียวปัจจุบัน หารด้วยจำนวนเฟสทั้งหมด", "ตู้ควบคุมของแยกนั้นเอง"],
            ["6", "เวลาตั้งแต่เปลี่ยนเฟสล่าสุด หารด้วย 60 วินาที", "นาฬิกาในตู้ควบคุม"],
            ["7 – 12", "สภาพของแยกข้างเคียง 2 แยก แยกละ 3 ตัวเลข",
             "สายสื่อสารระหว่างแยก (ปริมาณข้อมูลน้อยมาก)"]]
    for i, row in enumerate(body, start=1):
        for j, v in enumerate(row):
            c = tbl.cell(i, j); c.text = v
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.name = Pt(13), FONT
                    r.font.color.rgb = INK if j == 0 else INK2
                    r.font.bold = (j == 0)
            c.fill.solid(); c.fill.fore_color.rgb = WHITE
    textbox(s, M, y + Inches(2.9), W - 2 * M, Inches(1.0),
            "ทุกแยกส่งเวกเตอร์ยาว 13 เท่ากันเสมอ เพราะโครงข่ายประสาทมีขนาดอินพุตตายตัว "
            "แยกที่มีเลนหรือแยกข้างเคียงน้อยกว่าจะเติมศูนย์\n"
            "ไม่มีช่องใดเลยที่เป็นข้อมูลระดับเมือง — จึงติดตั้งแยกใครแยกมันได้จริง",
            size=14.5, color=INK2, line=1.35)

    prs.save(OUT)
    print(f">> {OUT}: {len(prs.slides.__iter__.__self__._sldIdLst)} slides")
    print(f">> {n} content slides + {b} backup slides (cover is a placeholder)")


if __name__ == "__main__":
    build()
