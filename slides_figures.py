"""
Figures for the progress presentation.

Reads results_metrics.csv, like analyze_results.py does, so a number on a slide
and the number in the thesis table cannot drift apart. The robustness figures
are the exception and are constants here, because they come from distributed
runs (deploy_run.py) rather than from the metrics sweep - the command that
produced each one is written next to it.

Colours follow the data-viz palette: bars are coloured by the KIND of
controller (learned policy / no-RL reference), never by how well they scored -
colouring nominal bars by their value spends the identity channel re-encoding
what the bar length already shows.

    py slides_figures.py
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# --- palette (dataviz reference instance, light mode) ---
BLUE = "#2a78d6"        # categorical slot 1 - learned policy
ORANGE = "#eb6834"      # categorical slot 2 - the shared-actor family
GREY = "#898781"        # muted ink - no-RL reference conditions
INK = "#0b0b0b"
INK2 = "#52514e"
AXIS = "#c3c2b7"
GRID = "#e1e0d9"
SURFACE = "#ffffff"     # slides are white, as requested

THAI = "Leelawadee UI"
plt.rcParams.update({
    "font.family": THAI,
    "font.size": 13,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load(path="results_metrics.csv"):
    d = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path, newline="")):
        d[r["metric"]][r["method"]].append(float(r["value"]))
    return {m: {k: sum(v) / len(v) for k, v in per.items()} for m, per in d.items()}


def style_axes(ax):
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_visible(False)


def hbars(ax, labels, values, colors, fmt, title, unit, headroom=1.16):
    """Horizontal bars with the value written at each bar end.

    The unit goes in the title rather than on an axis: with the ticks removed
    there is no axis left to carry it, and a separate unit line above the plot
    collides with the title at slide aspect ratios.
    """
    y = range(len(labels))
    ax.barh(y, values, color=colors, height=0.62)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=12)
    ax.invert_yaxis()
    span = max(values)
    for i, v in enumerate(values):
        ax.text(v + span * 0.015, i, fmt.format(v), va="center",
                fontsize=12, color=INK)
    ax.set_xlim(0, span * headroom)
    ax.set_title(f"{title}  ({unit})", fontsize=14, fontweight="bold",
                 color=INK, pad=14, loc="left")
    style_axes(ax)


def fig_results(data):
    """Headline: the two metrics the thesis leads with."""
    order = ["MAPPO_independent", "QMIX", "VDN", "MAPPO_shared",
             "Always-switch", "Fixed-time"]
    nice = {"MAPPO_independent": "MAPPO อิสระ 10 สมอง", "QMIX": "QMIX",
            "VDN": "VDN", "MAPPO_shared": "MAPPO สมองเดียว",
            "Always-switch": "สลับตลอด (ไม่มี AI)", "Fixed-time": "ไฟตายตัว (เดิม)"}
    no_rl = {"Always-switch", "Fixed-time"}

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    for ax, (metric, title, unit, scale, fmt) in zip(axes, [
            ("corridor_travel_time", "เวลาเดินทางบนถนนสายหลัก", "วินาที", 1.0, "{:.0f}"),
            ("network_total_delay", "ความล่าช้ารวมทั้งเครือข่าย", "veh-h", 1 / 3600, "{:.0f}")]):
        vals = [data[metric][m] * scale for m in order]
        cols = [GREY if m in no_rl else BLUE for m in order]
        hbars(ax, [nice[m] for m in order], vals, cols, fmt, title, unit)

    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE),
               plt.Rectangle((0, 0), 1, 1, color=GREY)]
    fig.legend(handles, ["โมเดลที่เรียนรู้", "ตัวควบคุมอ้างอิง ไม่มี AI"],
               loc="lower center", ncol=2, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, -0.075, "ยิ่งน้อยยิ่งดี · เฉลี่ย 24 episode ต่อวิธี "
                          "(3 ช่วงเวลา × 8 seed) · สภาพจราจรเดียวกันทุกวิธี",
             ha="center", fontsize=11, color=INK2)
    fig.tight_layout()
    fig.savefig("fig_results.png", dpi=220, bbox_inches="tight", facecolor=SURFACE)
    print(">> fig_results.png")


def fig_onebrain(data):
    """The answer to the 'one brain cannot be multi-agent' critique."""
    rows = [("MAPPO อิสระ — 10 สมอง แยกกัน", "MAPPO_independent", BLUE),
            ("MAPPO สมองเดียว แชร์ทุกแยก", "MAPPO_shared", ORANGE),
            ("IA2C สมองเดียว แชร์ทุกแยก", "IA2C", ORANGE),
            ("สลับตลอด 15 วิ — ไม่มี AI", "Always-switch", GREY)]
    labels = [r[0] for r in rows]
    vals = [data["corridor_travel_time"][r[1]] for r in rows]
    cols = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(11.6, 4.3))
    hbars(ax, labels, vals, cols, "{:.0f}", "เวลาเดินทางบนถนนสายหลัก", "วินาที",
          headroom=1.52)

    # Bracket the three the test cannot tell apart. The claim is the NULL
    # result, so it is drawn as one group rather than three separate bars.
    # Placed clear of the value labels, which sit just past each bar end.
    top = max(vals)
    x = top * 1.10
    ax.plot([x, x * 1.015, x * 1.015, x], [1, 1, 3, 3], color=INK2, linewidth=1.1)
    ax.text(x * 1.035, 2, "ต่างกันอย่างไม่มีนัยสำคัญ\n(p = 0.59)",
            va="center", fontsize=11.5, color=INK2, linespacing=1.4)
    ax.annotate("", xy=(vals[0], -0.55), xytext=(vals[3], -0.55),
                arrowprops=dict(arrowstyle="<->", color=BLUE, linewidth=1.4))
    ax.text((vals[0] + vals[3]) / 2, -0.85, "เร็วกว่า 275 วินาที  (p < 0.0001)",
            ha="center", fontsize=12.5, color=BLUE, fontweight="bold")
    ax.set_ylim(3.6, -1.25)

    fig.text(0.5, -0.03, "ทดสอบแบบจับคู่ 24 episode เดียวกัน · permutation test "
                         "ปรับด้วย Holm-Bonferroni",
             ha="center", fontsize=11, color=INK2)
    fig.tight_layout()
    fig.savefig("fig_onebrain.png", dpi=220, bbox_inches="tight", facecolor=SURFACE)
    print(">> fig_onebrain.png")


def fig_robustness():
    """Graceful degradation of the distributed controller.

    Constants, not from the CSV - each is one full episode of the distributed
    system on the evening scenario, seed 10001:
      10/10   py deploy_run.py --no-dashboard --route-idx 2 --seed 10001
      8/10    ... --kill 257287343,269822794
      loss    ... --drop-rate 0.5
      0/10    ... --kill <all ten>
    The two ends coincide with rows already in results_metrics.csv, which is
    the point of the slide.
    """
    rows = [("ครบ 10 ตัว", -985.5, BLUE, "= ผลที่รายงานไว้เป๊ะ"),
            ("ข้อความหาย 50%", -1045.5, BLUE, ""),
            ("ตาย 2 ตัว", -1137.4, BLUE, ""),
            ("ตายทั้ง 10 ตัว", -1915.3, GREY, "= ไฟตายตัวเป๊ะ")]
    labels = [r[0] for r in rows]
    vals = [-r[1] for r in rows]          # plot the penalty as a positive length
    cols = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(11.2, 3.8))
    hbars(ax, labels, vals, cols, "-{:.0f}", "ผลเมื่อตัวควบคุมล้มเหลว",
          "คะแนนรวม — แท่งสั้นกว่า = ดีกว่า", headroom=1.46)
    # Annotations sit at one fixed x past the longest bar, so they line up
    # with each other instead of chasing each bar's own end.
    note_x = max(vals) * 1.12
    for i, r in enumerate(rows):
        if r[3]:
            ax.text(note_x, i, r[3], va="center", fontsize=11.5,
                    color=INK2, style="italic")

    fig.text(0.5, -0.04, "ระบบกระจายศูนย์ 10 process · แยกที่ตัวควบคุมตาย "
                         "จะกลับไปใช้ไฟตายตัวเอง",
             ha="center", fontsize=11, color=INK2)
    fig.tight_layout()
    fig.savefig("fig_robustness.png", dpi=220, bbox_inches="tight", facecolor=SURFACE)
    print(">> fig_robustness.png")


# Status palette (dataviz reference instance, fixed - never themed). Used here
# because these bars encode STATE, not identity: done / in progress / not
# started. Each bar carries its own text label as well, so the state is never
# communicated by colour alone.
ST_DONE = "#0ca30c"
ST_DOING = "#fab219"
ST_TODO = "#898781"

# Work packages: (name, percent complete, planned finish).
# Percentages are judged against what each package still needs, not against
# effort already spent - a package is only 100% when nothing is left in it.
PACKAGES = [
    ("สภาพแวดล้อมจำลอง + ข้อมูลจราจรจริง", 100, "เสร็จแล้ว"),
    ("พัฒนาและเทรนโมเดล MARL 3 ตระกูล", 100, "เสร็จแล้ว"),
    ("การประเมินผลและทดสอบทางสถิติ", 100, "เสร็จแล้ว"),
    ("ระบบนำไปใช้จริงแบบกระจายศูนย์", 90, "ต้นเดือนหน้า"),
    ("การทดลองความทนทานเต็มชุด", 30, "กลางเดือนหน้า"),
    ("ปรับจูนโมเดลที่ดีที่สุด", 25, "กลางเดือนหน้า"),
    ("เรียบเรียงปริญญานิพนธ์", 15, "ปลายเดือนถัดไป"),
]


def fig_progress():
    """Progress against plan, one bar per work package.

    A percent-complete bar rather than a calendar Gantt on purpose: the real
    schedule has a five-month gap between the first phase and the rest, which a
    linear time axis renders as one enormous empty stripe and nothing else.
    What the reviewer needs to read here is how much of each package is left.
    """
    names = [p[0] for p in PACKAGES]
    pcts = [p[1] for p in PACKAGES]
    cols = [ST_DONE if p == 100 else (ST_DOING if p > 0 else ST_TODO) for p in pcts]

    fig, ax = plt.subplots(figsize=(12.4, 4.2))
    y = range(len(names))
    # the remaining part of each package, so "what is left" is visible as area
    ax.barh(y, [100] * len(names), color="#f0efec", height=0.62)
    ax.barh(y, pcts, color=cols, height=0.62)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=13)
    ax.invert_yaxis()
    for i, (p, target) in enumerate([(p[1], p[2]) for p in PACKAGES]):
        ax.text(101.5, i, f"{p}%", va="center", fontsize=13, fontweight="bold",
                color=INK)
        ax.text(112, i, target, va="center", fontsize=12, color=INK2)
    ax.set_xlim(0, 145)
    ax.set_title("ความก้าวหน้าของแต่ละงาน  (%)", fontsize=15, fontweight="bold",
                 color=INK, pad=14, loc="left")
    ax.text(112, -0.95, "กำหนดแล้วเสร็จ", fontsize=12, color=AXIS)
    style_axes(ax)

    # Only legend the states that actually appear. An entry for "not started"
    # with no bar behind it sends the reader hunting for a grey bar that is
    # not there - and "nothing is at zero" is a claim the status slide makes
    # in words, where it can be qualified.
    present = [(c, lb) for c, lb in ((ST_DONE, "เสร็จแล้ว"),
                                     (ST_DOING, "กำลังดำเนินการ"),
                                     (ST_TODO, "ยังไม่เริ่ม")) if c in cols]
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in present],
               [lb for _, lb in present],
               loc="lower center", ncol=len(present), frameon=False, fontsize=12,
               bbox_to_anchor=(0.42, -0.04))
    fig.tight_layout()
    fig.savefig("fig_progress.png", dpi=220, bbox_inches="tight", facecolor=SURFACE)
    print(">> fig_progress.png")


if __name__ == "__main__":
    if THAI not in {f.name for f in font_manager.fontManager.ttflist}:
        raise SystemExit(f"font {THAI!r} not found - Thai text would render as boxes")
    data = load()
    fig_results(data)
    fig_onebrain(data)
    fig_robustness()
    fig_progress()
