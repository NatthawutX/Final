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
import os
import shutil
import subprocess

# =====================================================
# Real-world Turning Count Data (averaged over 2 days)
# Units: vehicles per hour (veh/hr)
# =====================================================
TURNING_COUNTS = {
    "257288852": {  # 4-way intersection
        "morning": {
            "N->E": 275, "N->S": 233, "N->W": 153,
            "E->N": 278, "E->S": 19,  "E->W": 429,
            "S->N": 236, "S->E": 43,  "S->W": 247,
            "W->N": 115, "W->E": 364, "W->S": 145,
        },
        "midday": {
            "N->E": 231, "N->S": 145, "N->W": 85,
            "E->N": 280, "E->S": 18,  "E->W": 344,
            "S->N": 122, "S->E": 41,  "S->W": 178,
            "W->N": 111, "W->E": 336, "W->S": 66,
        },
        "evening": {
            "N->E": 362, "N->S": 308, "N->W": 202,
            "E->N": 365, "E->S": 25,  "E->W": 563,
            "S->N": 310, "S->E": 55,  "S->W": 330,
            "W->N": 153, "W->E": 485, "W->S": 192,
        }
    },
    "269822794": {  # 3-way intersection (no West approach)
        "morning": {
            "N->E": 149, "N->S": 173,
            "E->N": 177, "E->S": 36,
            "S->N": 227, "S->E": 50,
        },
        "midday": {
            "N->E": 102, "N->S": 127,
            "E->N": 138, "E->S": 29,
            "S->N": 194, "S->E": 42,
        },
        "evening": {
            "N->E": 123, "N->S": 310,
            "E->N": 257, "E->S": 29,
            "S->N": 323, "S->E": 41,
        }
    }
}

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
    for direction, vph in corridor_demand.items():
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
        print(f"  [Corridor] {direction}: {vph} veh/hr")

    # 3. Add background traffic AFTER our flows (all begin="0" flows above
    #    must precede any <vehicle depart="..."> for SUMO's time-ordering rule)
    target_edges = get_target_edges()
    if os.path.exists(background_file):
        try:
            bg_tree = ET.parse(background_file)
            bg_root = bg_tree.getroot()
            bg_added = 0
            bg_skipped = 0
            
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
                        else:
                            root.append(child)
                            bg_added += 1
                elif child.tag != "vType": # route definitions, etc.
                    root.append(child)
                    
            print(f"  [Background] Added {bg_added} vehicles, skipped {bg_skipped} (would interfere with calibrated junctions)")
        except Exception as e:
            print(f"  Warning: Could not parse background file {background_file}: {e}")

    # Write XML with proper formatting
    ET.indent(root, space="    ")
    tree = ET.ElementTree(root)
    tree.write(output_file, encoding="UTF-8", xml_declaration=True)
    
    print(f"  >> {output_file}: {flow_count} flows, {total_vph} total veh/hr")
    return flow_count


def print_summary():
    """Print a summary table of turning counts across all scenarios."""
    print("\n" + "=" * 65)
    print("TURNING COUNT SUMMARY (veh/hr, averaged over 2 days)")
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
    print("=" * 50)
    print("Route Generation from Real-World Turning Counts")
    print("=" * 50)
    
    # Print summary
    print_summary()
    
    # Generate route files for each scenario
    print("\n\nGenerating route files...")
    scenarios = ["morning", "midday", "evening"]
    unrepaired = []
    for scenario in scenarios:
        output = f"routes_{scenario}.rou.xml"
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
