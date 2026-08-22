"""Check every route against what the network can actually do.

A route is a list of edges. For it to be drivable, each consecutive pair must be
joined by a real connection. SUMO is started with --ignore-route-errors, so a
route with an impossible turn is loaded anyway: the vehicle drives up to that
turn, stops, and never moves again - permanently blocking the lane behind it
even while its signal is green. That is invisible in aggregate metrics and looks
exactly like a deadlock in the GUI.

    python validate_routes.py                       # check the three scenario files
    python validate_routes.py --fix                 # also write *_valid.rou.xml
"""
import argparse
import xml.etree.ElementTree as ET
from collections import Counter

import sumolib

DEFAULT_FILES = ["routes.rou.xml", "routes_morning.rou.xml",
                 "routes_midday.rou.xml", "routes_evening.rou.xml"]


def build_successors(net):
    """edge id -> set of edge ids reachable by a real connection."""
    succ = {}
    for edge in net.getEdges():
        outs = set()
        for lane in edge.getLanes():
            for conn in lane.getOutgoing():
                outs.add(conn.getToLane().getEdge().getID())
        succ[edge.getID()] = outs
    return succ


def first_break(edges, succ):
    """Return (index, from_edge, to_edge) of the first impossible transition."""
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        if a not in succ:
            return i, a, b
        if b not in succ[a]:
            return i, a, b
    return None


def check_file(path, succ, fix=False):
    try:
        tree = ET.parse(path)
    except (FileNotFoundError, ET.ParseError) as e:
        print(f"  {path}: cannot read ({e})")
        return
    root = tree.getroot()

    total = bad = 0
    breaks = Counter()
    to_remove = []

    for parent in root.iter():
        for route in list(parent.findall("route")):
            edges = (route.get("edges") or "").split()
            if len(edges) < 2:
                continue
            total += 1
            b = first_break(edges, succ)
            if b:
                bad += 1
                breaks[(b[1], b[2])] += 1
                to_remove.append((parent, route))

    print(f"\n{path}")
    print(f"  routes: {total}, impossible: {bad} ({100 * bad / max(total, 1):.1f}%)")
    for (a, c), n in breaks.most_common(8):
        print(f"    {n:4d} x  {a}  ->  {c}   (no connection)")

    if fix and bad:
        for parent, route in to_remove:
            # drop the vehicle/flow that owns the route, not just the route
            owner = route if route.tag != "route" else parent
            if owner is not root and owner.tag in ("vehicle", "trip", "flow"):
                for p in root.iter():
                    if owner in list(p):
                        p.remove(owner)
                        break
            else:
                parent.remove(route)
        out = path.replace(".rou.xml", "_valid.rou.xml")
        tree.write(out, encoding="UTF-8", xml_declaration=True)
        print(f"  -> wrote {out} with {bad} unusable entries removed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", default="map.net.xml")
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES)
    parser.add_argument("--fix", action="store_true",
                        help="write a cleaned *_valid.rou.xml next to each input")
    args = parser.parse_args()

    net = sumolib.net.readNet(args.net)
    succ = build_successors(net)
    print(f">> {args.net}: {len(succ)} edges")

    for path in args.files:
        check_file(path, succ, fix=args.fix)


if __name__ == "__main__":
    main()
