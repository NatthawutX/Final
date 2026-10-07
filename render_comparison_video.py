"""
Side-by-side video of two controllers on the same episode, drawn from the
simulation's own output - no screen recording.

Every vehicle is a dot (red = halted, blue = moving) and every signalized
movement a tick at the end of its lane in the colour it is showing. Both panels
share one clock, and the traffic that enters the network is identical in both,
so what differs is only what the controllers do with it.

Each episode is played through evaluate_metrics.run_episode - the function
that produced the result CSVs - with SUMO floating-car and TLS switch-state
output added. Those outputs do not change the simulation, and that is checked:
the script stops unless each episode's metrics equal the CSV row for it.

    py render_comparison_video.py                          # evening, minutes 30-40
    py render_comparison_video.py --demand x2              # heavy traffic
    py render_comparison_video.py --methods Always-switch,QMIX_phase --start 900

Writes videos/<scenario>_<seed>[_demand]_<a>_vs_<b>.mp4 (videos/ is gitignored).
Needs imageio + imageio-ffmpeg (pip), which bundle their own ffmpeg.
"""
import argparse
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection

from compare_algorithms import BASE_SEEDS
from evaluate_mappo import action_mode_for, reported_row
from evaluate_metrics import SCENARIO_NAMES, build_method_registry, run_episode
from sumo_env import env_creator

sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import sumolib  # noqa: E402

LABEL = {"Always-switch": "สลับไฟทุก 15 วิ (ไม่มี AI)",
         "MAPPO_independent_phase": "MAPPO 10 สมอง (AI)",
         "MAPPO_independent_phase_300k": "MAPPO 10 สมอง (AI)", "QMIX_phase_300k": "QMIX (AI)",
         "MAPPO_independent_phase_300k_fix": "MAPPO 10 สมอง (AI)", "QMIX_phase_300k_fix": "QMIX (AI)",
         "QMIX_phase": "QMIX (AI)", "VDN_phase": "VDN (AI)",
         "MaxPressure": "Max Pressure", "Fixed-time": "ไฟรอบยาว", "SOTL": "SOTL"}
SCENARIO_TH = {"morning": "ช่วงเช้า", "midday": "ช่วงกลางวัน", "evening": "ช่วงเย็น"}
HALTED, MOVING = "#d03b3b", "#2a78d6"
SIG = {"G": "#0ca30c", "g": "#0ca30c", "y": "#fab219", "Y": "#fab219"}
SIG_RED = "#d03b3b"
ROAD, CORRIDOR, INK, INK2 = "#d9d8d2", "#9c9a92", "#0b0b0b", "#52514e"
WORK = "run_logs"


def play(method, scenario_idx, seed, route_file, demand, start, step, tls_ids):
    tag = f"{method.replace('-', '_')}"
    add = os.path.join(WORK, f"_vid_tls_{tag}.add.xml")
    tls_out = f"_vid_tls_{tag}.xml"
    with open(add, "w") as f:
        f.write("<additional>\n" + "".join(
            f'    <timedEvent type="SaveTLSSwitchStates" source="{t}" dest="{tls_out}"/>\n'
            for t in tls_ids) + "</additional>\n")
    fcd = os.path.join(WORK, f"_vid_fcd_{tag}.xml")
    mode = action_mode_for(method, "auto")
    env = env_creator({"net_file": "map.net.xml", "route_file": route_file, "sim_max_time": 3600,
                       "action_mode": mode,
                       "extra_sumo_args": ["--fcd-output", fcd,
                                           "--device.fcd.begin", str(start),
                                           "--device.fcd.period", str(step),
                                           "--additional-files", add]})
    n_actions = env.action_spaces[env.possible_agents[0]].n
    predict_fn = build_method_registry(torch.device("cpu"), n_actions=n_actions)[method](env)
    metrics = run_episode(env, predict_fn, scenario_idx, seed,
                          os.path.join(WORK, f"_vid_tripinfo_{tag}.xml"))
    env.close()

    ref, source = reported_row(mode, demand, method, SCENARIO_NAMES[scenario_idx], seed)
    if ref is None:
        print(f"   !! {method}: no reported row to check against")
    else:
        gap = max(abs(metrics[k] - v) for k, v in ref.items() if k in metrics and v == v)
        if gap != 0.0:
            raise SystemExit(f"{method}: differs from {source} (gap {gap}) - the recording "
                             f"changed the simulation")
        print(f"   {method}: identical to the reported episode in {source}")

    frames = {}
    for ev, el in ET.iterparse(fcd):
        if el.tag == "timestep":
            vs = list(el)
            frames[float(el.get("time"))] = (
                np.array([float(v.get("x")) for v in vs]),
                np.array([float(v.get("y")) for v in vs]),
                np.array([float(v.get("speed")) < 0.1 for v in vs], dtype=bool))
            el.clear()
    states = defaultdict(list)
    for el in ET.parse(os.path.join(WORK, tls_out)).getroot():
        states[el.get("id")].append((float(el.get("time")), el.get("state")))
    return metrics, frames, states


def state_at(seq, t):
    """The state string a light was showing at time t (switch log is sorted)."""
    cur = seq[0][1] if seq else ""
    for ts, st in seq:
        if ts > t:
            break
        cur = st
    return cur


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", default="Always-switch,MAPPO_independent_phase_300k_fix")
    p.add_argument("--scenario", choices=SCENARIO_NAMES, default="evening")
    p.add_argument("--seed", type=int, default=BASE_SEEDS[0])
    p.add_argument("--demand", choices=["", "x1.5", "x2"], default="")
    p.add_argument("--start", type=int, default=1800, help="first simulated second shown")
    p.add_argument("--duration", type=int, default=600, help="simulated seconds shown")
    p.add_argument("--step", type=int, default=2, help="simulated seconds per frame")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    methods = args.methods.split(",")
    if len(methods) != 2:
        raise SystemExit("--methods takes exactly two, comma-separated")
    sfx = f"_{args.demand}" if args.demand else ""
    route_file = ",".join(f"routes_{s}{sfx}.rou.xml" for s in SCENARIO_NAMES)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs("videos", exist_ok=True)
    out = args.out or os.path.join(
        "videos", f"{args.scenario}_{args.seed}{sfx}_{methods[0]}_vs_{methods[1]}.mp4")

    net = sumolib.net.readNet("map.net.xml")
    tls_ids = [t.getID() for t in net.getTrafficLights()]
    # one tick per controlled movement, at the end of its incoming lane
    ticks = []                      # (tls id, link index, x, y)
    for t in net.getTrafficLights():
        seen = set()
        for inl, outl, idx in t.getConnections():
            if (inl.getID(), idx) in seen:
                continue
            seen.add((inl.getID(), idx))
            x, y = inl.getShape()[-1]
            ticks.append((t.getID(), idx, x, y))
    lanes = [ln.getShape() for e in net.getEdges() for ln in e.getLanes()]
    corridor = set()
    with open("routes_evening.rou.xml", encoding="utf-8") as f:
        for ev, el in ET.iterparse(f):
            if el.tag == "vehicle" and el.get("id", "").startswith("f_corridor_"):
                corridor.update(el.find("route").get("edges").split())
            if len(corridor) > 12:
                break
    corr_lanes = [ln.getShape() for e in corridor for ln in net.getEdge(e).getLanes()]

    scen = SCENARIO_NAMES.index(args.scenario)
    runs = [(m, *play(m, scen, args.seed, route_file, args.demand, args.start, args.step, tls_ids))
            for m in methods]

    times = [t for t in sorted(runs[0][2]) if args.start <= t < args.start + args.duration]
    (x0, y0), (x1, y1) = net.getBBoxXY()
    plt.rcParams.update({"font.family": "Leelawadee UI"})
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    # each half: the map on the left, a live counter column on its right
    axes = [fig.add_axes([0.01 + 0.5 * i, 0.02, 0.31, 0.83]) for i in range(2)]
    dots, sigs, counters, totals = [], [], [], []
    for i, (ax, (method, metrics, frames, states)) in enumerate(zip(axes, runs)):
        ax.add_collection(LineCollection(lanes, colors=ROAD, linewidths=1.0, zorder=1))
        ax.add_collection(LineCollection(corr_lanes, colors=CORRIDOR, linewidths=2.0, zorder=1))
        ax.set_xlim(x0 - 50, x1 + 50)
        ax.set_ylim(y0 - 50, y1 + 50)
        ax.set_aspect("equal")
        ax.axis("off")
        sigs.append(ax.scatter([k[2] for k in ticks], [k[3] for k in ticks], s=26, marker="s",
                               c=SIG_RED, zorder=3, linewidths=0))
        dots.append(ax.scatter([], [], s=20, zorder=4, linewidths=0))
        cx = 0.33 + 0.5 * i
        fig.text(cx, 0.80, LABEL.get(method, method).replace(" (", "\n("), fontsize=19,
                 fontweight="bold", color=INK, va="top", linespacing=1.3)
        fig.text(cx, 0.68, "รถที่จอดรออยู่ตอนนี้ (คัน)", fontsize=15, color=INK2, va="top")
        counters.append(fig.text(cx, 0.635, "", fontsize=64, fontweight="bold",
                                 color=HALTED, va="top"))
        totals.append(fig.text(cx, 0.46, "", fontsize=14, color=INK2, va="top"))
        fig.text(cx, 0.30, "ทั้งชั่วโมง (ค่าที่รายงานในเล่ม)", fontsize=13, color=INK2, va="top")
        fig.text(cx, 0.26,
                 f"สายหลัก {metrics['corridor_travel_time']:.0f} วิ/คัน\n"
                 f"ความล่าช้ารวม {metrics['network_total_delay'] / 3600:.1f} veh-h",
                 fontsize=15, color=INK, va="top", linespacing=1.5)
    fig.add_artist(plt.Line2D([0.495, 0.495], [0.03, 0.86], color=ROAD, lw=1.2))
    clock = fig.text(0.5, 0.955, "", ha="center", fontsize=22, fontweight="bold", color=INK)
    fig.text(0.5, 0.915, f"{SCENARIO_TH[args.scenario]} · seed {args.seed}"
                         f"{' · ปริมาณจราจร ' + args.demand.replace('x', '') + ' เท่า' if args.demand else ''}"
                         " · รถชุดเดียวกันทั้งสองฝั่ง · จุดแดง = รถจอดรอ · จุดน้ำเงิน = รถกำลังวิ่ง "
                         "· สี่เหลี่ยมเล็กที่ปลายเลน = สีไฟ · เส้นเข้ม = ถนนสายหลัก",
             ha="center", fontsize=12, color=INK2)

    writer = imageio.get_writer(out, fps=args.fps, codec="libx264", quality=8,
                                macro_block_size=8)
    for i, t in enumerate(times):
        for k, (method, metrics, frames, states) in enumerate(runs):
            x, y, halted = frames.get(t, (np.empty(0), np.empty(0), np.empty(0, dtype=bool)))
            dots[k].set_offsets(np.column_stack([x, y]) if len(x) else np.empty((0, 2)))
            dots[k].set_color([HALTED if h else MOVING for h in halted])
            cols = []
            cache = {}
            for tls, idx, _, _ in ticks:
                if tls not in cache:
                    cache[tls] = state_at(states[tls], t)
                st = cache[tls]
                cols.append(SIG.get(st[idx], SIG_RED) if idx < len(st) else SIG_RED)
            sigs[k].set_color(cols)
            counters[k].set_text(f"{int(halted.sum())}")
            totals[k].set_text(f"จากรถทั้งหมด {len(x)} คันในโครงข่าย")
        clock.set_text(f"เวลาในการจำลอง  {int(t) // 60:02d}:{int(t) % 60:02d}")
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.append_data(frame)
        if i % 50 == 0:
            print(f"   frame {i}/{len(times)}")
    writer.close()
    print(f">> {out}  ({len(times)} frames, {len(times) / args.fps:.0f} s, "
          f"{args.step * args.fps}x real time)")


if __name__ == "__main__":
    main()
