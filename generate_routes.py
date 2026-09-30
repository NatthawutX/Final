"""
Generate SUMO route files from real-world turning count data.

Creates 3 scenario files (morning, midday, evening) with vehicle flows
based on field-measured turning counts at 2 intersections.

Usage:
    python generate_routes.py
    
Output:
    routes_morning.rou.xml
    routes_midday.rou.xml
    routes_evening.rou.xml
"""
import xml.etree.ElementTree as ET
import csv
import os
import random
import shutil
import subprocess

# =====================================================
# Edge-to-Direction Mapping (analyzed from network)
# =====================================================
EDGE_MAPPING = {
    "257288852": {
        "incoming": {
            "N": "-314723538",
            "S": "69366736#0",
            "E": "69366770#0",
            "W": "-69709912#6"
        },
        "outgoing": {
            "N": "69709913#0",
            "S": "-69366785#4",
            "E": "-69366770#2",
            "W": "69366770#3"
        }
    },
    "269822794": {
        "incoming": {
            "N": "-69366785#4",
            "E": "24836121#0",
            "S": "24836123#12"
        },
        "outgoing": {
            "N": "69366736#0",
            "E": "-24836121#1",
            "S": "-24836123#17"
        }
    }
}


# =====================================================
# Field turning counts, loaded from data/ rather than hard-coded here.
#
# They live in a CSV so the survey behind them can be cited: what was counted,
# when, for how long, and which vehicle classes were included.
# data/turning_counts.csv is laid out like the field spreadsheet (a row per
# movement, a column per period) so it can be pasted across without re-keying;
# data/survey_log.csv carries the provenance.
# =====================================================
COUNTS_CSV = os.path.join("data", "turning_counts.csv")
SURVEY_CSV = os.path.join("data", "survey_log.csv")
SCENARIOS = ("morning", "midday", "evening")


def load_survey_log(path=SURVEY_CSV):
    """Provenance per (junction, scenario)."""
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}. Counts must not be used without a "
                         f"record of how they were collected.")
    log = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["junction"].strip(), row["scenario"].strip())
            if key in log:
                raise SystemExit(f"{path}: duplicate row for {key}")
            log[key] = row
    return log


def load_turning_counts(path=COUNTS_CSV, survey_path=SURVEY_CSV):
    """{junction: {scenario: {movement: veh_per_hour}}} read from the CSV.

    Every check is fatal. A count that silently fails to load is a whole
    traffic stream missing from the simulation, and this repo has twice had to
    discard all of its results because a data fault produced plausible numbers
    rather than an error (permuted lane order, undrivable routes).
    """
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}")
    survey = load_survey_log(survey_path)

    counts, seen = {}, set()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected = ["junction", "movement", *SCENARIOS]
        if reader.fieldnames != expected:
            raise SystemExit(f"{path}: header is {reader.fieldnames}, expected {expected}")

        for lineno, row in enumerate(reader, start=2):
            junction = row["junction"].strip()
            movement = row["movement"].strip()
            if junction not in EDGE_MAPPING:
                raise SystemExit(f"{path} line {lineno}: unknown junction {junction!r}")
            if (junction, movement) in seen:
                raise SystemExit(f"{path} line {lineno}: duplicate {junction} {movement}")
            seen.add((junction, movement))

            if "->" not in movement:
                raise SystemExit(f"{path} line {lineno}: movement {movement!r} is not 'X->Y'")
            from_dir, to_dir = (d.strip() for d in movement.split("->"))
            if from_dir not in EDGE_MAPPING[junction]["incoming"]:
                raise SystemExit(f"{path} line {lineno}: {junction} has no {from_dir!r} approach")
            if to_dir not in EDGE_MAPPING[junction]["outgoing"]:
                raise SystemExit(f"{path} line {lineno}: {junction} has no {to_dir!r} exit")

            for scenario in SCENARIOS:
                raw = row[scenario].strip()
                if not raw.isdigit():
                    raise SystemExit(
                        f"{path} line {lineno}: {scenario} value {raw!r} for {junction} "
                        f"{movement} is not a whole number. Omit the row entirely if the "
                        f"movement does not exist.")
                counts.setdefault(junction, {}).setdefault(scenario, {})[movement] = int(raw)

    # The counts go into the flows as vehsPerHour over a 3600 s episode, so a
    # survey window that was not an hour has to be converted, never pasted.
    for junction in counts:
        for scenario in SCENARIOS:
            key = (junction, scenario)
            if key not in survey:
                raise SystemExit(f"{SURVEY_CSV}: no survey row for {key}")
            minutes = int(survey[key]["duration_min"])
            if minutes != 60:
                raise SystemExit(
                    f"{SURVEY_CSV}: {key} was counted over {minutes} min, but counts are used "
                    f"directly as vehsPerHour. Scale by 60/{minutes} first, or teach this "
                    f"loader to do it.")
            if not survey[key]["round1_date"].strip():
                print(f"  !! {SURVEY_CSV}: {key} has no survey date recorded")
    return counts


TURNING_COUNTS = load_turning_counts()


# =====================================================
# Motorcycle exclusion (2026-09-21).
#
# The counts were re-collected on the advisor's instruction to record cars
# only. SUMO's lane-based car-following model discharges vehicles singly from
# a queue; motorcycles in the field filter between lanes and gather at the
# stop line, which the model cannot represent, so counting them as whole
# vehicles overstated congestion roughly threefold.
#
# That argument is about the road, not about these two junctions. The
# synthetic corridor demand and the background trips were never separated by
# vehicle class either, so they take the same factor. Leaving them at their
# old level would assert that only the two surveyed junctions carry
# motorcycles, which contradicts the reason for excluding them.
#
# Derived from the same survey sessions counted two ways, at the same junctions
# and periods: 3,235 cars/h against 10,371 vehicles/h with motorcycles included.
# On this campus road network the difference is almost entirely motorcycles.
#
# Set to 1.0 to leave the non-field demand at its original level.
# =====================================================
CAR_SHARE_OF_OLD_COUNT = 3235 / 10371          # 0.3120

# Fixed so the subsample of background vehicles is identical on every run;
# without it the "same" scenario would differ between training and evaluation.
BACKGROUND_SAMPLE_SEED = 20260921

# =====================================================
# Demand-sensitivity scaling (--demand-scale), 1.0 = the surveyed demand.
#
# The cars-only counts understate the load motorcycles put on the road. A
# motorcycle is worth some fraction of a car (its passenger-car equivalent,
# PCE); with motorcycles at (10371 - 3235) / 3235 = 2.2x the number of cars in
# the same survey sessions, the car-equivalent demand is 1 + 2.2 * PCE times the
# cars-only counts - 1.55x at PCE 0.25, 1.73x at PCE 0.333 (the Thai Department
# of Highways' motorcycle PCU, Travelled Vehicle-kilometers on Highways Report
# 2024, Bureau of Highway Safety, 2025), 2.1x at PCE 0.5, and 3.2x (the mixed
# count itself) at PCE 1.
#
# Every demand source is scaled by the same factor - field counts, corridor
# demand and the background sample - for the same reason the motorcycle
# correction was applied to all three. The background draw uses the same RNG
# sequence at every scale, so the vehicles kept at 1.0x are a subset of those
# kept at 1.5x: a heavier scenario ADDS traffic to the lighter one rather than
# being a different random scenario. At 1.0 the output is byte-identical to the
# unscaled script; scaled files never overwrite the committed routes.
# =====================================================
DEMAND_SCALE = 1.0


# =====================================================
# Directional demand for the 6-intersection arterial corridor
# (Zone A: 375615699-375495905-257287343-257287339-5269551177-257178148)
#
# Not backed by field counts (only the 2 junctions above are calibrated) -
# this is a synthetic commute-style demand added specifically to give
# coordinated / green-wave control something to exploit along the corridor.
# Edges are exterior entry/exit points so vehicles are forced through the
# full chain of 6 traffic lights. Document as an assumption/limitation.
# =====================================================
CORRIDOR_ROUTE = {
    # into 375615699 (from 8606909796) -> out of 257178148 (towards 269822934)
    "eastbound": ("69366779#4", "-69709907#0"),
    # into 257178148 (from 269822934) -> out of 375615699 (towards 8606909796)
    "westbound": ("436969362#2", "-69366779#4"),
}

CORRIDOR_DEMAND = {
    # Asymmetric commute pattern: heavy inbound (eastbound) in the morning,
    # heavy outbound (westbound) in the evening, balanced at midday.
    "morning": {"eastbound": 300, "westbound": 80},
    "midday":  {"eastbound": 150, "westbound": 150},
    "evening": {"eastbound": 90,  "westbound": 320},
}


def get_target_edges():
    """Get all incoming/outgoing edges attached to our 2 calibrated intersections."""
    target_edges = set()
    for j_data in EDGE_MAPPING.values():
        target_edges.update(j_data["incoming"].values())
        target_edges.update(j_data["outgoing"].values())
    return target_edges

def generate_flow_file(scenario, output_file, background_file="routes.rou.xml", sim_duration=3600):
    """Generate a SUMO route file with <flow> elements + filtered background <vehicle>s."""
    
    root = ET.Element("routes")
    root.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
    root.set("xsi:noNamespaceSchemaLocation", "http://sumo.dlr.de/xsd/routes_file.xsd")
    
    # Default vehicle type for the generated flows
    ET.SubElement(root, "vType", {
        "id": "car",
        "accel": "2.6",
        "decel": "4.5",
        "sigma": "0.5",
        "length": "5",
        "minGap": "2.5",
        "maxSpeed": "16.67",
        "guiShape": "passenger"
    })
    
    flow_count = 0
    total_vph = 0
    # 1. Add our calibrated flows for the 2 intersections FIRST so SUMO loads them at t=0
    for junction_id, junction_data in TURNING_COUNTS.items():
        if scenario not in junction_data:
            continue
            
        for movement, vph in junction_data[scenario].items():
            if vph == 0:
                continue
            if DEMAND_SCALE != 1.0:
                vph = int(round(vph * DEMAND_SCALE))
                
            from_dir, to_dir = movement.split("->")
            
            # Get corresponding edges. This MUST be fatal, not a warning: a
            # movement that cannot be mapped is a whole traffic stream silently
            # missing from the simulation, and a warning line in this script's
            # output is easy to miss. Two earlier silent-data bugs in this repo
            # (permuted lane order, undrivable routes) each invalidated every
            # result that had been produced up to that point.
            try:
                from_edge = EDGE_MAPPING[junction_id]["incoming"][from_dir]
                to_edge = EDGE_MAPPING[junction_id]["outgoing"][to_dir]
            except KeyError as e:
                raise SystemExit(
                    f"Cannot map movement '{movement}' at junction {junction_id}: "
                    f"no edge for {e}. Either the direction is misspelled in the "
                    f"count data, or EDGE_MAPPING is missing that approach.")
            
            # Create flow element using 'from' and 'to'
            flow_id = f"f_{junction_id}_{from_dir}{to_dir}"
            ET.SubElement(root, "flow", {
                "id": flow_id,
                "type": "car",
                "from": from_edge,
                "to": to_edge,
                "begin": "0",
                "end": str(sim_duration),
                "vehsPerHour": str(vph),
                "departLane": "best",
                "departSpeed": "max"
            })
            
            flow_count += 1
            total_vph += vph

    # 2. Add directional corridor demand for the 6-intersection arterial
    #    (375615699<->375495905<->257287343<->257287339<->5269551177<->257178148).
    #    Background trips from randomTrips.py have scattered OD pairs with no
    #    dominant direction, so a coordinated policy has nothing consistent to
    #    exploit there. These flows give the corridor a directional commute
    #    pattern (peaks reverse between morning/evening) so green-wave
    #    coordination has a real signal to learn, instead of only existing on
    #    the 2 field-calibrated junctions. MUST be added here (begin="0"),
    #    before the background <vehicle> block below - SUMO's incremental
    #    route loader requires elements in non-decreasing depart/begin order,
    #    and a flow appended after depart="3597" vehicles gets silently
    #    dropped under --ignore-route-errors (verified empirically: 0 vehicles
    #    were emitted when this was placed after the background block).
    corridor_demand = CORRIDOR_DEMAND.get(scenario, {})
    for direction, nominal_vph in corridor_demand.items():
        # Same motorcycle correction as the field counts - see
        # CAR_SHARE_OF_OLD_COUNT. CORRIDOR_DEMAND keeps its original numbers so
        # the commute pattern stays readable next to the old results.
        vph = round(nominal_vph * CAR_SHARE_OF_OLD_COUNT * DEMAND_SCALE)
        if vph <= 0:
            continue
        from_edge, to_edge = CORRIDOR_ROUTE[direction]
        flow_id = f"f_corridor_{direction}"
        ET.SubElement(root, "flow", {
            "id": flow_id,
            "type": "car",
            "from": from_edge,
            "to": to_edge,
            "begin": "0",
            "end": str(sim_duration),
            "vehsPerHour": str(vph),
            "departLane": "best",
            "departSpeed": "max"
        })
        flow_count += 1
        total_vph += vph
        print(f"  [Corridor] {direction}: {vph} veh/hr "
              f"(from {nominal_vph} before the motorcycle correction)")

    # 3. Add background traffic AFTER our flows (all begin="0" flows above
    #    must precede any <vehicle depart="..."> for SUMO's time-ordering rule)
    target_edges = get_target_edges()
    if os.path.exists(background_file):
        try:
            bg_tree = ET.parse(background_file)
            bg_root = bg_tree.getroot()
            bg_added = 0
            bg_skipped = 0
            bg_dropped_mc = 0
            # The background trips carry no vehicle class, so the motorcycle
            # correction cannot be applied per vehicle - it is applied as a
            # subsample of the whole set instead. Seeded, because an unseeded
            # draw would make "the same scenario" differ between the file used
            # for training and the file used for evaluation.
            rng = random.Random(BACKGROUND_SAMPLE_SEED)
            
            # Copy vTypes from background if they exist and aren't 'car' (since we already added 'car')
            for child in bg_root:
                if child.tag == "vType" and child.get("id") != "car":
                    root.append(child)
                elif child.tag == "vehicle":
                    # Check if route touches our target intersections
                    route = child.find("route")
                    if route is not None:
                        # We don't modify the edges of a background vehicle.
                        # We just reject the WHOLE vehicle if ANY of its edges touch our target intersections.
                        edges = route.get("edges", "").split()
                        
                        # An edge and its reverse ("69366770#0" / "-69366770#0")
                        # are the two directions of one street, and both feed
                        # the junction, so a background vehicle on either side
                        # is filtered. Strip only the single leading sign, not
                        # every leading '-' the way lstrip('-') would.
                        def get_base_edge(e):
                            return e[1:] if e.startswith('-') else e

                        base_targets = {get_base_edge(e) for e in target_edges}
                        base_edges = {get_base_edge(e) for e in edges}
                        
                        # Until 2026-09-21 this also carried `or id == "75"`,
                        # an undocumented single-vehicle exclusion. Vehicle 75
                        # touches none of the calibrated edges; what was wrong
                        # with it was an undrivable transition at the end of its
                        # route (-790517004 -> 23841573#5, one of the 130 broken
                        # routes validate_routes.py still reports in
                        # routes.rou.xml). repair_routes() now truncates it -
                        # 62 routes are repaired with the exclusion gone, 61
                        # with it - and validate_routes.py reports 0 impossible
                        # routes in all three outputs. So it was a workaround
                        # from before route repair existed, and is dropped.
                        if any(e in base_targets for e in base_edges):
                            bg_skipped += 1
                        elif rng.random() >= min(1.0, CAR_SHARE_OF_OLD_COUNT * DEMAND_SCALE):
                            bg_dropped_mc += 1
                        else:
                            root.append(child)
                            bg_added += 1
                elif child.tag != "vType": # route definitions, etc.
                    root.append(child)
                    
            print(f"  [Background] Added {bg_added} vehicles, skipped {bg_skipped} "
                  f"(would interfere with calibrated junctions), "
                  f"dropped {bg_dropped_mc} by the motorcycle correction")
        except Exception as e:
            print(f"  Warning: Could not parse background file {background_file}: {e}")

    # Write XML with proper formatting
    ET.indent(root, space="    ")
    tree = ET.ElementTree(root)
    tree.write(output_file, encoding="UTF-8", xml_declaration=True)
    
    print(f"  >> {output_file}: {flow_count} flows, {total_vph} total veh/hr")
    return flow_count


def print_survey_consistency():
    """Check the two surveys against each other, using the road they share.

    257288852's south exit and 269822794's north approach are the same edge
    (-69366785#4), and likewise 269822794's north exit is 257288852's south
    approach (69366736#0). So everything counted leaving one junction on that
    side has to turn up entering the other, give or take the vehicles that
    join or leave at the driveways in between.

    This is the only independent check available on hand-counted data without
    going back to the roadside, so it is printed on every run and belongs in
    the write-up. A gap that suddenly widens means a transcription error.
    """
    a, b = EDGE_MAPPING["257288852"], EDGE_MAPPING["269822794"]
    assert a["outgoing"]["S"] == b["incoming"]["N"], "shared edge assumption broken"
    assert b["outgoing"]["N"] == a["incoming"]["S"], "shared edge assumption broken"

    print("\n" + "=" * 65)
    print("CROSS-SURVEY CONSISTENCY (the two junctions share one road)")
    print("=" * 65)
    print(f"{'period':<10}{'852 exits S':>13}{'794 enters N':>14}{'gap':>7}"
          f"{'794 exits N':>14}{'852 enters S':>14}{'gap':>7}")
    for scenario in SCENARIOS:
        m = TURNING_COUNTS["257288852"][scenario]
        n = TURNING_COUNTS["269822794"][scenario]
        out_s = sum(v for k, v in m.items() if k.endswith("->S"))
        in_n = sum(v for k, v in n.items() if k.startswith("N->"))
        out_n = sum(v for k, v in n.items() if k.endswith("->N"))
        in_s = sum(v for k, v in m.items() if k.startswith("S->"))
        print(f"{scenario:<10}{out_s:>13}{in_n:>14}{in_n - out_s:>+7}"
              f"{out_n:>14}{in_s:>14}{in_s - out_n:>+7}")


def print_summary():
    """Print a summary table of turning counts across all scenarios."""
    print("\n" + "=" * 65)
    print("TURNING COUNT SUMMARY (veh/hr, cars only - see data/survey_log.csv)")
    print("=" * 65)
    
    for junction_id, junction_data in TURNING_COUNTS.items():
        print(f"\n  Junction: {junction_id}")
        print(f"  {'Movement':<10} {'Morning':>10} {'Midday':>10} {'Evening':>10}")
        print(f"  {'-'*40}")
        
        all_movements = set()
        for scenario_data in junction_data.values():
            all_movements.update(scenario_data.keys())
        
        for movement in sorted(all_movements):
            morning = junction_data.get("morning", {}).get(movement, "-")
            midday = junction_data.get("midday", {}).get(movement, "-")
            evening = junction_data.get("evening", {}).get(movement, "-")
            print(f"  {movement:<10} {str(morning):>10} {str(midday):>10} {str(evening):>10}")
        
        # Total per scenario
        for scenario in ["morning", "midday", "evening"]:
            total = sum(junction_data.get(scenario, {}).values())
            print(f"  {'TOTAL':<10} " if scenario == "morning" else f"  {'':<10} ", end="")
        print()
        
        totals = []
        for scenario in ["morning", "midday", "evening"]:
            totals.append(sum(junction_data.get(scenario, {}).values()))
        print(f"  {'TOTAL':<10} {totals[0]:>10} {totals[1]:>10} {totals[2]:>10}")


def repair_routes(route_file, net_file="map.net.xml"):
    """Rewrite route_file with every undrivable route repaired by duarouter.

    This is a required step, not optional cleanup. The background routes
    inherited from routes.rou.xml contain turns the network does not allow -
    mostly U-turns - and SUMO runs with --ignore-route-errors, so it loads them
    anyway. A vehicle then drives up to the impossible turn, stops, and never
    moves again, blocking its lane permanently even while its signal is green.

    Measured on the evening scenario: 61 of 1702 routes were undrivable, and all
    three offending transitions fed traffic light 257287343 - which is why that
    one junction looked deadlocked in the GUI while every other junction ran
    normally. Repairing them cut total delay by about 16% and left roughly 220
    fewer vehicles stranded at the end of the episode, without changing any
    controller.

    Use validate_routes.py to check any route file for this condition.
    """
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        print("  !! SUMO_HOME not set - skipping route repair")
        return False

    duarouter = os.path.join(sumo_home, "bin", "duarouter")
    tmp_out = route_file.replace(".rou.xml", "_repaired.rou.xml")
    cmd = [duarouter, "--net-file", net_file, "--route-files", route_file,
           "--repair", "true", "--ignore-errors", "true",
           "--no-step-log", "true", "-o", tmp_out]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"  !! could not run duarouter ({e}) - leaving {route_file} unrepaired")
        return False

    if res.returncode != 0 or not os.path.exists(tmp_out):
        print(f"  !! duarouter failed for {route_file}: {res.stderr.strip()[:200]}")
        return False

    repaired = res.stderr.count("Repaired route")
    shutil.move(tmp_out, route_file)
    # duarouter expands <flow> into individual <vehicle> entries; the demand is
    # unchanged, just written per-vehicle instead of parametrically.
    print(f"  repaired {repaired} undrivable route(s) in {route_file}")
    return True


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--demand-scale", type=float, default=1.0,
                    help="multiply every demand source by this; see DEMAND_SCALE")
    ap.add_argument("--suffix", default=None,
                    help="output routes_<scenario><suffix>.rou.xml; defaults to "
                         "_x<scale> whenever the scale is not 1")
    cli = ap.parse_args()
    DEMAND_SCALE = cli.demand_scale
    suffix = cli.suffix if cli.suffix is not None else (
        "" if DEMAND_SCALE == 1.0 else f"_x{DEMAND_SCALE:g}")
    # The committed routes_<scenario>.rou.xml are what every reported result
    # was trained and evaluated on. Scaled demand must never land on them.
    if DEMAND_SCALE != 1.0 and suffix == "":
        raise SystemExit("--demand-scale other than 1 needs a non-empty --suffix; "
                         "it would otherwise overwrite the committed route files")
    if CAR_SHARE_OF_OLD_COUNT * DEMAND_SCALE > 1.0:
        print(f"!! background sample capped at 100%: {CAR_SHARE_OF_OLD_COUNT:.3f} x "
              f"{DEMAND_SCALE:g} > 1, so background grows less than the other sources")

    print("=" * 50)
    print("Route Generation from Real-World Turning Counts"
          + (f"  -  demand x{DEMAND_SCALE:g}" if DEMAND_SCALE != 1.0 else ""))
    print("=" * 50)

    # Print summary
    print_summary()
    print_survey_consistency()

    # Generate route files for each scenario
    print("\n\nGenerating route files...")
    scenarios = ["morning", "midday", "evening"]
    unrepaired = []
    for scenario in scenarios:
        output = f"routes_{scenario}{suffix}.rou.xml"
        generate_flow_file(scenario, output)
        if not repair_routes(output):
            unrepaired.append(output)

    # Shipping an unrepaired route file is the failure this whole script exists
    # to prevent - undrivable routes park a vehicle across a green lane forever
    # and inflated measured delay by ~16%. Never report success after it.
    if unrepaired:
        raise SystemExit(
            "\n!! ROUTE REPAIR FAILED for: " + ", ".join(unrepaired) +
            "\n!! These files contain undrivable routes. Do NOT train or"
            "\n!! evaluate on them - see repair_routes() and validate_routes.py.")

    print("\nDone! Generated 3 route files.")
    print("\nEach file already contains its own filtered copy of the background")
    print("traffic, so load ONE of them alone - adding routes.rou.xml as well")
    print("would double the background and re-admit the vehicles that were")
    print("deliberately filtered out of the two calibrated junctions:")
    print("  sumo -n map.net.xml -r routes_morning.rou.xml")
    print("  sumo -n map.net.xml -r routes_midday.rou.xml")
    print("  sumo -n map.net.xml -r routes_evening.rou.xml")
