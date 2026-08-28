"""
Build the progress presentation as an editable .pptx.

Follows the review outline the advisor set: problem & objectives, work plan,
results against plan, project status & obstacles, and communication. Sized for
a 10-minute slot, so 10 content slides at roughly a minute each, several of
them a single chart that can be delivered in one sentence.

Written as PowerPoint rather than a web page because Canva imports .pptx with
the text boxes still editable, flattens PDF into images, and cannot take HTML
at all. Diagrams are native PowerPoint shapes for the same reason - they
survive the import as movable objects rather than becoming a picture.

Charts come from slides_figures.py, which reads results_metrics.csv, so a
number on a slide and a number in the thesis table cannot drift apart.

Slides carrying a dashed placeholder need a screenshot pasted in; the
instruction is written inside each one.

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
GREEN = RGBColor(0x0C, 0xA3, 0x0C)
AMBER = RGBColor(0xC8, 0x8A, 0x00)
RULE = RGBColor(0xE1, 0xE0, 0xD9)
WASH = RGBColor(0xF7, 0xF7, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)
M = Inches(0.7)


def textbox(slide, x, y, w, h, text, size=18, color=INK, bold=False,
            align=PP_ALIGN.LEFT, space_after=8, line=1.25):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        p.line_spacing = line
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = FONT
    return tb


def bullets(slide, x, y, w, h, items, size=16, gap=10):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        text, bold, color = it if isinstance(it, tuple) else (it, False, INK2)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.3
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = FONT
    return tb


def slide_frame(prs, title, kicker=None, number=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    y = Inches(0.45)
    if kicker:
        textbox(s, M, y, W - 2 * M, Inches(0.3), kicker, size=13, color=BLUE, bold=True)
        y += Inches(0.34)
    textbox(s, M, y, W - 2 * M, Inches(0.55), title, size=28, bold=True, color=INK)
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, y + Inches(0.66), W - 2 * M, Pt(1.2))
    ln.fill.solid(); ln.fill.fore_color.rgb = RULE
    ln.line.fill.background(); ln.shadow.inherit = False
    if number is not None:
        textbox(s, W - Inches(1.3), H - Inches(0.55), Inches(0.6), Inches(0.3),
                str(number), size=12, color=MUTED, align=PP_ALIGN.RIGHT)
    return s, y + Inches(0.95)


def box(slide, x, y, w, h, text, fill=BLUE_L, edge=BLUE, size=13, color=INK,
        bold=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = slide.shapes.add_shape(shape, x, y, w, h)
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = edge; sh.line.width = Pt(1.0)
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 1.15
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = color; r.font.name = FONT
    return sh


def photo_slot(slide, x, y, w, h, what, why=""):
    """A dashed frame saying exactly which screenshot belongs here.

    Deliberately not an empty box: a placeholder that does not say what it
    wants gets filled with whatever is nearest to hand, or left empty.
    """
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sh.fill.solid(); sh.fill.fore_color.rgb = WASH
    sh.line.color.rgb = BLUE
    sh.line.width = Pt(1.25)
    sh.line.dash_style = 4      # dashed
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.15)
    lines = [("📷  วางภาพหน้าจอตรงนี้", True, BLUE), (what, True, INK)]
    if why:
        lines.append((why, False, INK2))
    for i, (t, b, c) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_after = Pt(5)
        p.line_spacing = 1.25
        r = p.add_run()
        r.text = t
        r.font.size = Pt(12.5 if i else 11.5)
        r.font.bold = b; r.font.color.rgb = c; r.font.name = FONT
    return sh


def stat(slide, x, y, w, value, label, color=BLUE):
    textbox(slide, x, y, w, Inches(0.6), value, size=38, bold=True, color=color,
            align=PP_ALIGN.CENTER, space_after=0)
    textbox(slide, x, y + Inches(0.6), w, Inches(0.5), label, size=12.5,
            color=INK2, align=PP_ALIGN.CENTER, space_after=0)


def picture(slide, path, y, width):
    if not os.path.exists(path):
        raise SystemExit(f"missing figure {path} - run: py slides_figures.py")
    pic = slide.shapes.add_picture(path, 0, y, width=width)
    pic.left = int((W - pic.width) / 2)
    return pic


# ---------------------------------------------------------------------------

def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    n = 0

    # ---------- cover ----------
    s = prs.slides.add_slide(prs.slide_layouts[6])
    textbox(s, M, Inches(2.2), W - 2 * M, Inches(1.3),
            "การควบคุมสัญญาณไฟจราจรแบบปรับตัวได้\nด้วยการเรียนรู้เสริมกำลังแบบหลายเอเจนต์",
            size=34, bold=True, color=INK, line=1.25)
    textbox(s, M, Inches(3.85), W - 2 * M, Inches(0.5),
            "Multi-Agent Reinforcement Learning for Adaptive Traffic Signal Control",
            size=16, color=INK2)
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, Inches(4.5), Inches(1.5), Pt(3))
    ln.fill.solid(); ln.fill.fore_color.rgb = BLUE
    ln.line.fill.background(); ln.shadow.inherit = False
    textbox(s, M, Inches(4.9), W - 2 * M, Inches(1.0),
            "รายงานความก้าวหน้า\n[ ชื่อ · อาจารย์ที่ปรึกษา · สาขา · วันที่ ]",
            size=15, color=MUTED)

    # ---------- 1. problem & objectives ----------
    n += 1
    s, y = slide_frame(prs, "ปัญหาและวัตถุประสงค์", "หัวข้อที่ 1", n)

    colw = Inches(6.6)
    textbox(s, M, y, colw, Inches(0.4), "ปัญหา", size=16, bold=True, color=INK)
    bullets(s, M, y + Inches(0.42), colw, Inches(1.5), [
        "ไฟจราจรในพื้นที่ศึกษาใช้แผนเวลาคงที่ แต่ความต้องการเดินทางช่วงเย็น "
        "สูงกว่าช่วงเที่ยงถึง 1.7 เท่า",
        "ตู้ควบคุมติดตั้งแยกใครแยกมัน จึงต้องการระบบที่แต่ละแยกตัดสินใจเองได้ "
        "และประสานกับแยกข้างเคียง",
    ], size=15, gap=8)

    yy = y + Inches(2.0)
    textbox(s, M, yy, colw, Inches(0.4), "วัตถุประสงค์", size=16, bold=True, color=INK)
    objs = [
        "พัฒนาโมเดล MARL ที่แต่ละแยกมีสมองของตัวเอง และนำไปติดตั้งแยกกันได้จริง",
        "เปรียบเทียบแนวทาง MARL หลายตระกูล เพื่อเลือกแนวทางที่ดีที่สุดโดยมีหลักฐานรองรับ",
        "ประเมินผลเทียบกับไฟจราจรแบบเดิม ด้วยวิธีที่ตรวจสอบทางสถิติได้",
    ]
    for i, o in enumerate(objs):
        oy = yy + Inches(0.45) + Inches(0.62) * i
        box(s, M, oy, Inches(0.42), Inches(0.42), str(i + 1), fill=BLUE, edge=BLUE,
            size=14, color=WHITE, bold=True, shape=MSO_SHAPE.OVAL)
        textbox(s, M + Inches(0.62), oy + Inches(0.04), colw - Inches(0.62),
                Inches(0.6), o, size=15, color=INK2)

    photo_slot(s, M + colw + Inches(0.35), y,
               W - M - (M + colw + Inches(0.35)), Inches(4.3),
               "เครือข่ายถนนใน SUMO ทั้ง 10 แยก",
               "เปิดด้วย  py deploy_run.py --gui --realtime 10\n"
               "แล้วซูมออกให้เห็นทั้งแผนที่ ก่อนแคปหน้าจอ")

    # ---------- 2. work plan ----------
    n += 1
    s, y = slide_frame(prs, "แผนการดำเนินงาน", "หัวข้อที่ 2", n)

    phases = [
        ("ระยะที่ 1", "ศึกษาปัญหา และสร้าง\nสภาพแวดล้อมจำลอง", "มี.ค. – เม.ย.", GREEN),
        ("ระยะที่ 2", "พัฒนาโมเดล MARL\nและตรวจสอบความถูกต้อง", "ส.ค. สัปดาห์ 3", GREEN),
        ("ระยะที่ 3", "เปรียบเทียบ 3 ตระกูล\nและทดสอบทางสถิติ", "ส.ค. สัปดาห์ 4", GREEN),
        ("ระยะที่ 4", "ระบบนำไปใช้จริง\nแบบกระจายศูนย์", "ส.ค. ปลายเดือน", GREEN),
        ("ระยะที่ 5", "ปรับจูน ทดลองเพิ่ม\nและเรียบเรียงเล่ม", "เดือนหน้าเป็นต้นไป", AMBER),
    ]
    bw = (W - 2 * M - Inches(0.4) * 4) / 5
    for i, (tag, name, when, col) in enumerate(phases):
        x = M + i * (bw + Inches(0.4))
        textbox(s, x, y, bw, Inches(0.3), tag, size=12.5, bold=True, color=col,
                align=PP_ALIGN.CENTER)
        box(s, x, y + Inches(0.36), bw, Inches(1.25), name,
            fill=WHITE if col is AMBER else BLUE_L,
            edge=col, size=13)
        textbox(s, x, y + Inches(1.72), bw, Inches(0.3), when, size=12,
                color=INK2, align=PP_ALIGN.CENTER)
        box(s, x, y + Inches(2.12), bw, Inches(0.34),
            "เสร็จแล้ว" if col is GREEN else "กำลังดำเนินการ",
            fill=col, edge=col, size=12, color=WHITE, bold=True)
        if i < 4:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                                   x + bw + Inches(0.08), y + Inches(0.9),
                                   Inches(0.24), Inches(0.16))
            a.fill.solid(); a.fill.fore_color.rgb = MUTED
            a.line.fill.background(); a.shadow.inherit = False

    yy = y + Inches(2.85)
    textbox(s, M, yy, W - 2 * M, Inches(0.35), "หลักการที่ยึดตลอดทั้งแผน",
            size=15, bold=True, color=INK)
    bullets(s, M, yy + Inches(0.42), W - 2 * M, Inches(1.4), [
        "เปรียบเทียบหลายแนวทางให้ครบก่อน แล้วจึงปรับจูนแนวทางที่ชนะเพียงตัวเดียว "
        "— เพื่อให้การเลือกโมเดลมีหลักฐาน ไม่ใช่การเดา",
        "ทุกผลการทดลองต้องทำซ้ำได้ และวัดด้วยไม้บรรทัดเดียวกันทุกวิธี",
    ], size=15, gap=8)

    # ---------- 3. progress against plan ----------
    n += 1
    s, y = slide_frame(prs, "ความก้าวหน้าเทียบกับแผน", "หัวข้อที่ 3", n)
    picture(s, "fig_progress.png", y - Inches(0.05), width=Inches(11.4))
    yy = H - Inches(1.5)
    for i, (v, l, c) in enumerate([("4 / 7", "งานที่เสร็จสมบูรณ์", GREEN),
                                   ("~75%", "ความก้าวหน้าโดยรวม", BLUE),
                                   ("0", "งานที่ยังไม่ได้เริ่ม", GREEN),
                                   ("ตามแผน", "สถานะเทียบกำหนดการ", GREEN)]):
        stat(s, M + i * ((W - 2 * M) / 4), yy, (W - 2 * M) / 4, v, l, color=c)

    # ---------- 4. results 1 ----------
    n += 1
    s, y = slide_frame(prs, "ผลการดำเนินงาน (1) : เปรียบเทียบโมเดล 3 ตระกูล",
                       "หัวข้อที่ 3", n)
    picture(s, "fig_results.png", y - Inches(0.05), width=Inches(11.5))
    yy = H - Inches(1.45)
    for i, (v, l) in enumerate([("−45%", "เวลาเดินทางบนถนนสายหลัก"),
                                ("−30%", "ความล่าช้ารวม"),
                                ("−27%", "รถที่ยังค้างในระบบ"),
                                ("7 / 8", "เมตริกที่ดีกว่าไฟตายตัว\nอย่างมีนัยสำคัญ")]):
        stat(s, M + i * ((W - 2 * M) / 4), yy, (W - 2 * M) / 4, v, l)

    # ---------- 5. results 2 ----------
    n += 1
    s, y = slide_frame(prs, "ผลการดำเนินงาน (2) : แต่ละแยกต้องมีสมองของตัวเอง",
                       "หัวข้อที่ 3", n)
    picture(s, "fig_onebrain.png", y - Inches(0.05), width=Inches(10.3))
    textbox(s, M, H - Inches(1.35), W - 2 * M, Inches(0.95),
            "โมเดลที่ใช้สมองก้อนเดียวแชร์ทุกแยก ทั้ง MAPPO และ IA2C วัดแล้ว “แยกไม่ออก” "
            "จากตัวควบคุมที่สลับไฟทุก 15 วินาทีโดยไม่ดูสภาพจราจรเลย\n"
            "ส่วนแบบ 10 สมองแยกกัน เร็วกว่าตัวควบคุมเดียวกันนั้น 275 วินาที "
            "— ยืนยันว่าการแยกสมองให้ผลจริง ไม่ใช่แค่การอ้าง",
            size=14.5, color=INK2, line=1.35)

    # ---------- 6. results 3: deployment ----------
    n += 1
    s, y = slide_frame(prs, "ผลการดำเนินงาน (3) : ระบบนำไปใช้จริงแบบกระจายศูนย์",
                       "หัวข้อที่ 3", n)
    bullets(s, M, y, Inches(4.6), Inches(2.6), [
        ("10 แยก = 10 โปรเซสแยกกันจริง", True, INK),
        "แต่ละตัวโหลดเฉพาะโมเดลของแยกตัวเอง 75 KB",
        "คุยกับแยกข้างเคียงโดยตรง 3 ตัวเลข ทุก 15 วินาที",
        ("ให้ผลตรงกับโค้ดเดิมทุกหลักทศนิยม", True, INK),
        "ผลต่างเท่ากับ 0.0 พอดี",
        ("ตัวควบคุมตาย ระบบไม่ล่ม", True, INK),
        "แยกนั้นกลับไปใช้ไฟตายตัวเองภายใน 1 รอบ",
    ], size=14, gap=6)
    pic = s.shapes.add_picture("fig_robustness.png", Inches(5.5), y + Inches(0.1),
                               width=Inches(5.2))
    photo_slot(s, Inches(10.95), y, Inches(1.7), Inches(1.55),
               "Task Manager", "ให้เห็น py.exe 11 ตัว")
    photo_slot(s, Inches(5.5), y + Inches(2.7), Inches(5.2), Inches(1.75),
               "หน้าจอ Dashboard ตอนกดสั่งให้ตัวควบคุมตาย 1 ตัว",
               "ต้องเห็นจุดแดง 1 จุด และจุดเหลือง 2 จุด — ภาพนี้สำคัญที่สุด")

    # ---------- 7. status ----------
    n += 1
    s, y = slide_frame(prs, "สถานะโครงงาน", "หัวข้อที่ 4", n)
    cw = (W - 2 * M - Inches(0.6)) / 3
    cols = [
        ("เสร็จแล้ว", GREEN, [
            "สภาพแวดล้อมจำลองจากแผนที่จริง + ข้อมูลนับรถจริง 2 แยก",
            "โมเดล MARL ครบ 3 ตระกูล (IPPO / MAPPO / VDN-QMIX)",
            "การประเมิน 216 episode พร้อมทดสอบนัยสำคัญทางสถิติ",
            "ระบบควบคุมแบบกระจายศูนย์ 10 โปรเซส ทดสอบแล้ว",
        ]),
        ("กำลังดำเนินการ", AMBER, [
            "ปรับจูนโมเดลที่ชนะ โดยเฉพาะน้ำหนักในฟังก์ชันรางวัล",
            "การทดลองความทนทานเต็มชุด (ตายกี่ตัว / สายหลุดกี่ %)",
            "เรียบเรียงปริญญานิพนธ์",
        ]),
        ("ยังไม่ได้เริ่ม", MUTED, [
            "ไม่มีงานใดที่ยังไม่ได้เริ่มเลย",
            "ทุกงานในแผนเริ่มดำเนินการแล้วอย่างน้อยบางส่วน",
        ]),
    ]
    for i, (head, col, items) in enumerate(cols):
        x = M + i * (cw + Inches(0.3))
        box(s, x, y, cw, Inches(0.45), head, fill=col, edge=col, size=14,
            color=WHITE, bold=True)
        bullets(s, x + Inches(0.05), y + Inches(0.62), cw - Inches(0.1),
                Inches(3.0), [f"•  {t}" for t in items], size=13.5, gap=9)

    # ---------- 8. problems ----------
    n += 1
    s, y = slide_frame(prs, "ปัญหาและอุปสรรคที่พบ", "หัวข้อที่ 4", n)
    rows = [
        ("ลำดับข้อมูลนำเข้าไม่คงที่ระหว่างการรัน",
         "Python สลับลำดับภายในทุกครั้งที่รัน ทำให้โมเดลเห็นข้อมูลสลับช่องกัน",
         "บังคับเรียงลำดับตายตัว — ผลก่อนหน้านั้นต้องทิ้งและเทรนใหม่ทั้งหมด"),
        ("เส้นทางรถที่ขับไม่ได้จริง 61 เส้นทาง",
         "รถวิ่งไปถึงจุดที่ต้องเลี้ยวในทิศที่ถนนไม่มี แล้วจอดค้างถาวร ปิดกั้นเลนแม้ไฟเขียว",
         "ตรวจซ่อมเส้นทางอัตโนมัติ — ความล่าช้าที่วัดได้เคยสูงเกินจริง 16%"),
        ("โมเดลยุบตัวไปหาพฤติกรรมไร้ประโยชน์",
         "บางอัลกอริทึมได้คะแนนดูดี แต่จริงๆ สลับไฟรัวๆ โดยไม่อ่านสภาพจราจรเลย",
         "ออกแบบฟังก์ชันรางวัลใหม่ + เพิ่มตัวควบคุมอ้างอิงไว้จับอาการนี้"),
        ("ทรัพยากรเครื่องจำกัด (4 คอร์)",
         "เทรนพร้อมกันหลายตัวไม่ได้ ต้องรันทีละตัว",
         "วางลำดับการทดลองให้รันต่อเนื่อง และตั้งเกณฑ์หยุดอัตโนมัติ"),
    ]
    hdr_y = y
    for j, h in enumerate(["ปัญหาที่พบ", "ผลกระทบ", "การแก้ไข"]):
        xs = [M, M + Inches(4.0), M + Inches(8.3)]
        ws = [Inches(3.8), Inches(4.1), Inches(3.6)]
        textbox(s, xs[j], hdr_y, ws[j], Inches(0.3), h, size=13, bold=True, color=BLUE)
    for i, (a, b, c) in enumerate(rows):
        ry = hdr_y + Inches(0.45) + Inches(1.02) * i
        textbox(s, M, ry, Inches(3.8), Inches(0.9), a, size=13.5, bold=True, color=INK)
        textbox(s, M + Inches(4.0), ry, Inches(4.1), Inches(0.9), b, size=13, color=INK2)
        textbox(s, M + Inches(8.3), ry, Inches(3.6), Inches(0.9), c, size=13, color=INK2)
        if i < len(rows) - 1:
            ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, ry + Inches(0.88),
                                    W - 2 * M, Pt(0.8))
            ln.fill.solid(); ln.fill.fore_color.rgb = RULE
            ln.line.fill.background(); ln.shadow.inherit = False

    # ---------- 9. remaining work ----------
    n += 1
    s, y = slide_frame(prs, "งานที่เหลือ กำหนดแล้วเสร็จ และความพร้อม", "หัวข้อที่ 4", n)
    items = [
        ("1", "ปรับน้ำหนักในฟังก์ชันรางวัล เพื่อลดผลกระทบต่อถนนสายรอง",
         "กลางเดือนหน้า", "เครื่องมือวัดพร้อมแล้ว เหลือรันทดลอง"),
        ("2", "การทดลองความทนทานเต็มชุด (ตายกี่ตัว / สายหลุดกี่ %)",
         "กลางเดือนหน้า", "ระบบทดสอบสร้างเสร็จแล้ว เหลือรันเก็บผล"),
        ("3", "รัน VDN / QMIX ให้ได้งบการเทรนเท่ากับ MAPPO",
         "ต้นเดือนหน้า", "สคริปต์พร้อม ใช้เวลาเครื่องประมาณ 4 ชั่วโมง"),
        ("4", "เรียบเรียงปริญญานิพนธ์และจัดทำรูปประกอบ",
         "ปลายเดือนถัดไป", "ผลการทดลองครบแล้ว ตัวเลขไม่ต้องรันซ้ำ"),
    ]
    for j, h in enumerate(["งานที่เหลือ", "คาดว่าเสร็จ", "ความพร้อม"]):
        xs = [M + Inches(0.55), M + Inches(6.6), M + Inches(8.5)]
        textbox(s, xs[j], y, Inches(3.5), Inches(0.3), h, size=13, bold=True, color=BLUE)
    for i, (num, task, when, ready) in enumerate(items):
        ry = y + Inches(0.45) + Inches(0.78) * i
        box(s, M, ry, Inches(0.4), Inches(0.4), num, fill=BLUE, edge=BLUE,
            size=13, color=WHITE, bold=True, shape=MSO_SHAPE.OVAL)
        textbox(s, M + Inches(0.55), ry + Inches(0.03), Inches(5.9), Inches(0.6),
                task, size=14, color=INK)
        textbox(s, M + Inches(6.6), ry + Inches(0.03), Inches(1.8), Inches(0.6),
                when, size=13.5, bold=True, color=AMBER)
        textbox(s, M + Inches(8.5), ry + Inches(0.03), Inches(4.0), Inches(0.6),
                ready, size=13, color=INK2)

    yy = y + Inches(3.75)
    box(s, M, yy, W - 2 * M, Inches(0.95),
        "ความพร้อมสำหรับงานที่เหลือ : ผลการทดลองหลักเสร็จครบและตรวจสอบทางสถิติแล้ว "
        "งานที่เหลือเป็นการรันเพิ่มบนเครื่องมือที่สร้างไว้แล้ว\n"
        "ไม่มีงานส่วนใดที่ยังต้องพัฒนาระบบขึ้นมาใหม่",
        fill=BLUE_L, edge=BLUE, size=14.5, color=INK)

    # ---------- 10. communication ----------
    n += 1
    s, y = slide_frame(prs, "การสื่อสารและการนำเสนอ", "หัวข้อที่ 5", n)
    bullets(s, M, y, Inches(7.0), Inches(3.6), [
        ("การจัดเก็บและติดตามงาน", True, INK),
        "โค้ด โมเดล และผลการทดลองทั้งหมดเก็บบน Git repository เดียว "
        "แต่ละการเปลี่ยนแปลงบันทึกเหตุผลไว้ ย้อนกลับได้ทุกขั้น",
        "ผลการทดลองดิบเก็บเป็นไฟล์ CSV — กราฟและค่าสถิติทุกตัวสร้างจากไฟล์เดียวกัน "
        "จึงไม่มีทางไม่ตรงกัน",
        ("การนำเสนอผลงาน", True, INK),
        "สาธิตระบบทำงานจริงได้ทันที ทั้งภาพจำลองการจราจร และหน้าจอติดตามสถานะ 10 แยก",
        "สาธิตการจำลองความล้มเหลวให้เห็นสดๆ ว่าระบบยังทำงานต่อได้",
        ("แผนการรายงานต่อไป", True, INK),
        "รายงานความก้าวหน้าต่ออาจารย์ที่ปรึกษาเป็นระยะ พร้อมผลการทดลองที่ทำซ้ำได้",
        "จัดทำรูปประกอบและตารางสำหรับเล่มปริญญานิพนธ์จากผลชุดเดียวกันนี้",
    ], size=14, gap=7)
    photo_slot(s, Inches(8.1), y, Inches(4.5), Inches(2.5),
               "หน้า GitHub repository ของโครงงาน",
               "ให้เห็นรายการ commit ที่บันทึกการทำงานต่อเนื่อง")
    box(s, Inches(8.1), y + Inches(2.75), Inches(4.5), Inches(1.0),
        "พร้อมสาธิตระบบจริงหลังการนำเสนอ\nหากคณะกรรมการต้องการ",
        fill=BLUE_L, edge=BLUE, size=14, color=INK, bold=True)

    prs.save(OUT)
    print(f">> {OUT}")
    print(f">> {n} content slides + cover")


if __name__ == "__main__":
    build()
