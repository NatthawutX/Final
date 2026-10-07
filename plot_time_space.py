"""
Time-space diagram of the corridor: every corridor vehicle's trajectory against
the signal each junction shows it, for two controllers on the SAME episode.

The standard traffic-engineering picture of coordination. A trajectory that
runs straight through a junction met a green; a flat step is a stop at red. The
difference between always-switch and the learned controller is the green-wave
effect behind the corridor travel-time result, drawn instead of averaged.

Each episode is played through evaluate_metrics.run_episode - the function
that produced the result CSVs - with SUMO's floating-car output and a
switch-state log added. Those two outputs are write-only and do not change the
simulation, and that is checked rather than assumed: the episode's metrics are
compared with the row the CSV holds for it, and the script stops if they
differ.

    py plot_time_space.py                                   # evening, westbound (the peak)
    py plot_time_space.py --scenario morning --direction eastbound
    py plot_time_space.py --methods Always-switch,QMIX_phase --window 1800,3000
"""
import argparse
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from compare_algorithms import BASE_SEEDS
from evaluate_mappo import action_mode_for, reported_row
from evaluate_metrics import SCENARIO_NAMES, build_method_registry, run_episode
from sumo_env import env_creator

sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import sumolib  # noqa: E402

ROUTES = "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml"
SCENARIO_TH = {"morning": "เช้า", "midday": "กลางวัน", "evening": "เย็น"}
_NET = []


def sumolib_net():
    if not _NET:
        _NET.append(sumolib.net.readNet("map.net.xml"))
    return _NET[0]
LABEL = {"Always-switch": "สลับไฟทุก 15 วิ (ไม่มี AI)",
         "MAPPO_independent_phase": "MAPPO 10 สมอง (เลือกเฟส)",
         "MAPPO_independent_phase_300k": "MAPPO 10 สมอง (300k)", "QMIX_phase_300k": "QMIX (300k)",
         "MAPPO_independent_phase_300k_fix": "MAPPO 10 สมอง (300k)", "QMIX_phase_300k_fix": "QMIX (300k)",
         "QMIX_phase": "QMIX (เลือกเฟส)", "MaxPressure": "Max Pressure",
         "Fixed-time": "ไฟรอบยาว", "SOTL": "SOTL"}
GREEN, AMBER, RED = "#0ca30c", "#fab219", "#d03b3b"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
TRAJ = "#2a78d6"
OUT_DIR = "run_logs"


def corridor_route(direction):
    """The single route every corridor vehicle of this direction drives."""
    with open("routes_evening.rou.xml", encoding="utf-8") as f:
        for ev, el in ET.iterparse(f):
            if el.tag == "vehicle" and el.get("id", "").startswith(f"f_corridor_{direction}."):
                return el.find("route").get("edges").split()
    raise SystemExit(f"no f_corridor_{direction} vehicle in the route file")


def signal_points(net, edges):
    """[(distance along the route, tls id, link indices)] for every signalized
    crossing, found from the network's controlled connections - the movement
    from edge k to edge k+1 - so a junction that is part of a joined cluster is
    found too."""
    out, dist = [], 0.0
    for a, b in zip(edges, edges[1:]):
        dist += net.getEdge(a).getLength()
        for tls in net.getTrafficLights():
            links = sorted({idx for inl, outl, idx in tls.getConnections()
                            if inl.getEdge().getID() == a and outl.getEdge().getID() == b})
            if links:
                out.append((dist, tls.getID(), links))
    return out


def write_inputs(edges, tls_ids, tag):
    edge_file = os.path.join(OUT_DIR, f"_ts_edges_{tag}.txt")
    with open(edge_file, "w") as f:
        f.write("\n".join(f"edge:{e}" for e in edges) + "\n")
    add_file = os.path.join(OUT_DIR, f"_ts_tls_{tag}.add.xml")
    tls_out = os.path.join(OUT_DIR, f"_ts_tls_{tag}.xml")
    with open(add_file, "w") as f:
        f.write("<additional>\n")
        for t in tls_ids:
            f.write(f'    <timedEvent type="SaveTLSSwitchStates" source="{t}" dest="{os.path.basename(tls_out)}"/>\n')
        f.write("</additional>\n")
    return edge_file, add_file, tls_out


def play(method, scenario_idx, seed, edges, tls_ids, direction):
    tag = method.replace("-", "_")
    edge_file, add_file, tls_out = write_inputs(edges, tls_ids, tag)
    fcd = os.path.join(OUT_DIR, f"_ts_fcd_{tag}.xml")
    action_mode = action_mode_for(method, "auto")
    env = env_creator({"net_file": "map.net.xml", "route_file": ROUTES, "sim_max_time": 3600,
                       "action_mode": action_mode,
                       "extra_sumo_args": ["--fcd-output", fcd,
                                           "--fcd-output.filter-edges.input-file", edge_file,
                                           "--additional-files", add_file]})
    n_actions = env.action_spaces[env.possible_agents[0]].n
    registry = build_method_registry(torch.device("cpu"), n_actions=n_actions)
    predict_fn = registry[method](env)
    metrics = run_episode(env, predict_fn, scenario_idx, seed,
                          os.path.join(OUT_DIR, f"_ts_tripinfo_{tag}.xml"))
    env.close()

    reported, source = reported_row(action_mode, "", method, SCENARIO_NAMES[scenario_idx], seed)
    if reported is None:
        print(f"   !! {method}: no reported row to check against")
    else:
        gap = max(abs(metrics[k] - v) for k, v in reported.items() if k in metrics and v == v)
        if gap != 0.0:
            raise SystemExit(f"{method}: episode differs from {source} (gap {gap}) - "
                             f"the extra outputs changed the simulation, not plotting it")
        print(f"   {method}: identical to the reported episode in {source}")

    # distance along the corridor = where this edge starts + position on it.
    # Inside a junction (lane ids starting with ':') the vehicle is held at
    # the end of the edge it came from.
    start, d = {}, 0.0
    for e in edges:
        start[e] = d
        d += sumolib_net().getEdge(e).getLength()
    traj = defaultdict(list)
    prefix = f"f_corridor_{direction}."
    for ev, el in ET.iterparse(fcd):
        if el.tag == "timestep":
            t = float(el.get("time"))
            for v in el:
                vid = v.get("id", "")
                if not vid.startswith(prefix):
                    continue
                lane = v.get("lane", "")
                edge = lane.rsplit("_", 1)[0]
                speed = float(v.get("speed"))
                if edge in start:
                    traj[vid].append((t, start[edge] + float(v.get("pos")), speed))
                elif traj[vid]:
                    traj[vid].append((t, traj[vid][-1][1], speed))
            el.clear()

    states = defaultdict(list)    # tls id -> [(time, state string)]
    root = ET.parse(tls_out).getroot()
    for el in root:
        states[el.get("id")].append((float(el.get("time")), el.get("state")))
    return metrics, traj, states


def colour_of(state, links):
    chars = {state[i] for i in links if i < len(state)}
    if chars & {"G", "g"}:
        return GREEN
    if chars & {"y", "Y"}:
        return AMBER
    return RED


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", default="Always-switch,MAPPO_independent_phase_300k_fix")
    p.add_argument("--scenario", choices=SCENARIO_NAMES, default="evening")
    p.add_argument("--direction", choices=["eastbound", "westbound"], default=None,
                   help="Default: the peak direction of the scenario")
    p.add_argument("--seed", type=int, default=BASE_SEEDS[0])
    p.add_argument("--window", default="1800,2700", help="start,end in simulated seconds")
    p.add_argument("--out", default="fig_time_space.png")
    args = p.parse_args()

    direction = args.direction or {"morning": "eastbound", "midday": "eastbound",
                                   "evening": "westbound"}[args.scenario]
    t0, t1 = (float(x) for x in args.window.split(","))
    methods = args.methods.split(",")
    os.makedirs(OUT_DIR, exist_ok=True)

    net = sumolib_net()
    edges = corridor_route(direction)
    points = signal_points(net, edges)
    total = sum(net.getEdge(e).getLength() for e in edges)
    tls_ids = sorted({t for _, t, _ in points})
    print(f">> {args.scenario}, {direction}, seed {args.seed}: {len(points)} signalized "
          f"crossings over {total:.0f} m")

    runs = [(m, *play(m, SCENARIO_NAMES.index(args.scenario), args.seed, edges, tls_ids, direction))
            for m in methods]

    plt.rcParams.update({"font.family": "Leelawadee UI", "font.size": 11})
    fig, axes = plt.subplots(1, len(runs), figsize=(6.4 * len(runs), 5.6), sharey=True)
    axes = [axes] if len(runs) == 1 else axes
    for ax, (method, metrics, traj, states) in zip(axes, runs):
        # signal bars: the colour each junction shows the corridor movement
        for dist, tls, links in points:
            seq = states[tls]
            # the log records every switch of the whole light, including ones
            # that leave the corridor movement unchanged - merge those runs so
            # the bar is solid blocks rather than hairline slivers
            runs_ = []
            for (ta, st), (tb, _) in zip(seq, seq[1:] + [(t1 + 1, None)]):
                a, b = max(ta, t0), min(tb, t1)
                if b <= a:
                    continue
                c = colour_of(st, links)
                if runs_ and runs_[-1][2] == c and runs_[-1][1] >= a:
                    runs_[-1][1] = b
                else:
                    runs_.append([a, b, c])
            h = total * 0.014
            for a, b, c in runs_:
                ax.broken_barh([(a, b - a)], (dist - h / 2, h), facecolors=c,
                               edgecolor="none", zorder=4)
        stops = 0
        for vid, pts in traj.items():
            pts = [p for p in pts if t0 - 400 <= p[0] <= t1]
            if len(pts) < 2:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=TRAJ, lw=0.9,
                    alpha=0.85, zorder=3)
            # a stop = the vehicle comes to a halt (SUMO's halting threshold,
            # 0.1 m/s) at a time inside the window
            for (_, _, va), (tb, _, vb) in zip(pts, pts[1:]):
                if va >= 0.1 > vb and t0 <= tb <= t1:
                    stops += 1
        ax.set_xlim(t0, t1)
        ax.set_ylim(0, total)
        ticks = range(int(t0), int(t1) + 1, 300)
        ax.set_xticks(list(ticks))
        ax.set_xticklabels([f"{t // 60:.0f}" for t in ticks])
        ax.set_xlabel("เวลาในช่วงจำลอง (นาที)", color=INK2)
        ax.grid(True, axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"{LABEL.get(method, method)}\nรถสายหลักจอด {stops} ครั้งในช่วงนี้ · "
                     f"ทั้งชั่วโมงเฉลี่ย {metrics['corridor_travel_time']:.0f} วิ/คัน",
                     loc="left", fontsize=12, color=INK)
    axes[0].set_yticks([d for d, _, _ in points])
    axes[0].set_yticklabels([f"แยก {i + 1}" for i in range(len(points))])
    axes[0].set_ylabel(f"ระยะทางตามถนนสายหลัก ({'ขาออก' if direction == 'westbound' else 'ขาเข้า'})",
                       color=INK2)
    fig.text(0.5, -0.02, f"ช่วง{SCENARIO_TH[args.scenario]} · seed {args.seed} · สภาพจราจรเดียวกันทั้งสองภาพ · "
                         "เส้นน้ำเงิน = รถแต่ละคันบนสายหลัก · แถบที่แต่ละแยก = สีไฟที่รถบนสายหลักเห็น "
                         "(เขียว / เหลือง / แดง) · เส้นแบนราบ = รถจอดรอ",
             ha="center", fontsize=9.5, color=INK2)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f">> {args.out}")


if __name__ == "__main__":
    main()
