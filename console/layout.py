"""
Static picture of the network for the operator console.

Built once, after the first environment exists, from two sources that cannot
disagree with what the controllers run:

  - map.net.xml through sumolib: road geometry, which incoming lane feeds which
    outgoing lane at every signal link, and the turn direction of that link;
  - the environment's own tls_phases: which signal-program phases count as
    green phases, in the order the action indices refer to them.

So "phase 2" on a console button is exactly action 2 for that junction, and the
movements listed under it are the links whose lamp is green in that phase.
The network has no geo-projection, so the map is drawn in SUMO's own metres;
it needs no internet connection, which matters in an exam room.
"""
import json
import math
import os
import sys

if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import sumolib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES_FILE = os.path.join(HERE, "junction_names.json")

TURN_TH = {"s": "ตรง", "l": "เลี้ยวซ้าย", "r": "เลี้ยวขวา", "t": "กลับรถ", "T": "กลับรถ",
           "L": "ซ้ายเฉียง", "R": "ขวาเฉียง"}
# the two junctions whose turning counts were surveyed in the field
SURVEYED = {"257288852", "269822794"}


def _approach(lane):
    """Compass side a lane's traffic comes FROM, from its last shape segment."""
    shape = lane.getShape()
    (x0, y0), (x1, y1) = shape[-2], shape[-1]
    # travel heading is (x1-x0, y1-y0); traffic comes from the opposite side
    ang = math.degrees(math.atan2(-(y1 - y0), -(x1 - x0)))
    if -45 <= ang < 45:
        return "ตะวันออก"
    if 45 <= ang < 135:
        return "เหนือ"
    if -135 <= ang < -45:
        return "ใต้"
    return "ตะวันตก"


def build_layout(net_file, topo, tls_phases):
    net = sumolib.net.readNet(net_file)
    names = {}
    if os.path.exists(NAMES_FILE):
        with open(NAMES_FILE, encoding="utf-8") as f:
            names = json.load(f)

    roads = []
    for e in net.getEdges():
        if e.getFunction() == "internal":
            continue
        roads.append([[round(x, 1), round(y, 1)] for x, y in e.getShape()])
    (x0, y0), (x1, y1) = net.getBBoxXY()

    junctions = {}
    for k, tls in enumerate(topo["agent_order"]):
        node = topo["nodes"][tls]
        ph = tls_phases[tls]
        states = [p.state for p in ph["logic"].getPhases()]

        links = []          # (link index, in lane, out lane, turn)
        for in_lane, out_lane, idx in net.getTLS(tls).getConnections():
            conn = [c for c in in_lane.getOutgoing() if c.getToLane() == out_lane]
            turn = conn[0].getDirection() if conn else "s"
            links.append((idx, in_lane, turn))

        approach = {}
        for _, lane, _ in links:
            approach[lane.getID()] = _approach(lane)

        phases = []
        for g, sumo_idx in enumerate(ph["green_indices"]):
            state = states[sumo_idx]
            moves = {}
            green_lanes = set()
            for idx, lane, turn in links:
                if idx < len(state) and state[idx] in "Gg":
                    side = approach[lane.getID()]
                    t = TURN_TH.get(turn, turn)
                    moves.setdefault(side, [])
                    if t not in moves[side]:
                        moves[side].append(t)
                    green_lanes.add(lane.getID())
            phases.append({
                "index": g,
                "movements": [{"from": s, "turns": moves[s]} for s in
                              ("เหนือ", "ตะวันออก", "ใต้", "ตะวันตก") if s in moves],
                # observation lanes this phase serves (for per-phase queues)
                "lanes": [ln for ln in node["lanes"] if ln in green_lanes],
            })

        junctions[tls] = {
            "label": names.get(tls, f"แยก {k + 1}"),
            "x": node["x"], "y": node["y"],
            "n_green": node["n_green"],
            "neighbors": node["neighbors"],
            "surveyed": tls in SURVEYED,
            "lanes": [{"id": ln, "from": approach.get(ln, "-")} for ln in node["lanes"]],
            "phases": phases,
        }

    return {"bounds": [x0, y0, x1, y1], "roads": roads,
            "order": topo["agent_order"], "junctions": junctions}
