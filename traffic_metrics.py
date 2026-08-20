"""
Phase G: traffic-engineering metrics that a per-intersection reward cannot see.

Why this exists: compare_algorithms.py scores policies on the summed LOCAL
reward - which is exactly the objective the independent (IPPO/IA2C) agents are
trained to maximize. Coordination between intersections does not primarily show
up there; it shows up as vehicles crossing the whole arterial without stopping
(green wave), as fewer stops per vehicle, and as downstream queues not backing
up into upstream junctions (spillback). Grading a coordination method purely on
a per-intersection scorecard measures the wrong thing.

Two independent sources are used:

1. SUMO's own tripinfo output (exact, zero runtime cost) - per-vehicle travel
   time, stop count and time loss. Enabled via SumoMultiAgentEnv(tripinfo_file=...).
2. Lane occupancy sampled from traci at each decision boundary (every 15s) -
   for spillback, which tripinfo cannot express.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np
import sumolib

# Vehicle ids SUMO generates from the corridor <flow> elements written by
# generate_routes.py (flow id "f_corridor_eastbound" -> "f_corridor_eastbound.0",
# ".1", ...). These are the only vehicles guaranteed to traverse the full
# 6-intersection arterial, so they are the green-wave test probe.
CORRIDOR_PREFIXES = ("f_corridor_eastbound.", "f_corridor_westbound.")

# SUMO default passenger car: length 5.0m + minGap 2.5m. A standing queue of
# N vehicles therefore occupies about N * 7.5m of lane.
QUEUE_SLOT_METERS = 7.5

# A lane is counted as spilling back when its standing queue reaches this
# fraction of the lane's length, i.e. the queue has grown back far enough to
# block (or nearly block) the upstream junction.
SPILLBACK_RATIO = 0.85


def parse_tripinfo(path):
    """Parse a SUMO tripinfo XML into a list of per-vehicle dicts.

    Includes vehicles that never finished (written because the env passes
    --tripinfo-output.write-unfinished); those carry arrival="-1".
    """
    if not os.path.exists(path):
        return []

    records = []
    for el in ET.parse(path).getroot().iter("tripinfo"):
        records.append({
            "id": el.get("id", ""),
            "duration": float(el.get("duration", 0.0)),
            "route_length": float(el.get("routeLength", 0.0) or 0.0),
            "waiting_time": float(el.get("waitingTime", 0.0)),
            "stops": float(el.get("waitingCount", 0.0)),
            "time_loss": float(el.get("timeLoss", 0.0)),
            "arrived": float(el.get("arrival", -1.0)) >= 0.0,
        })
    return records


def summarize_tripinfo(records):
    """Aggregate per-vehicle records into the Phase G network + corridor metrics."""
    if not records:
        return {k: float("nan") for k in (
            "corridor_travel_time", "corridor_stops", "corridor_time_loss",
            "corridor_n", "network_stops", "network_time_loss",
            "network_total_delay", "throughput", "unfinished")}

    corridor = [r for r in records if r["id"].startswith(CORRIDOR_PREFIXES)]

    def mean(vals):
        return float(np.mean(vals)) if vals else float("nan")

    return {
        # --- corridor (green-wave probe) ---
        "corridor_travel_time": mean([r["duration"] for r in corridor]),
        "corridor_stops": mean([r["stops"] for r in corridor]),
        "corridor_time_loss": mean([r["time_loss"] for r in corridor]),
        "corridor_n": len(corridor),
        # --- whole network ---
        "network_stops": mean([r["stops"] for r in records]),
        "network_time_loss": mean([r["time_loss"] for r in records]),
        # total (not mean) delay in vehicle-seconds - the headline "how much
        # human time did this policy waste" number
        "network_total_delay": float(sum(r["time_loss"] for r in records)),
        "throughput": sum(1 for r in records if r["arrived"]),
        "unfinished": sum(1 for r in records if not r["arrived"]),
    }


class SpillbackMonitor:
    """Counts spillback at the traffic lights an env controls.

    Sampled from outside the env (once per env.step(), i.e. every
    decision_interval seconds) rather than inside it, so training pays nothing.

    Reported as:
      spillback_rate  - fraction of (lane, sample) pairs found spilling back;
                        comparable across episodes of different length
      spillback_lane_steps - raw count, useful for debugging
    """

    def __init__(self, env):
        self.env = env
        net = sumolib.net.readNet(env.net_file)
        self.lane_length = {}
        for agent in env.possible_agents:
            for lane in env.tls_lanes[agent]:
                try:
                    self.lane_length[lane] = net.getLane(lane).getLength()
                except KeyError:
                    # lane not present in the net (shouldn't happen, but a
                    # missing length must not kill an evaluation run)
                    continue
        self.reset()

    def reset(self):
        self.lane_steps = 0
        self.spillback_lane_steps = 0

    def sample(self):
        """Call once after each env.step() while the connection is still live."""
        conn = self.env.conn
        for lane, length in self.lane_length.items():
            if length <= 0:
                continue
            try:
                halting = conn.lane.getLastStepHaltingNumber(lane)
            except Exception:
                # connection closed mid-episode (crash/teleport shutdown);
                # stop sampling rather than propagating into the eval loop
                return
            self.lane_steps += 1
            if (halting * QUEUE_SLOT_METERS) / length >= SPILLBACK_RATIO:
                self.spillback_lane_steps += 1

    def result(self):
        rate = (self.spillback_lane_steps / self.lane_steps) if self.lane_steps else float("nan")
        return {"spillback_rate": rate,
                "spillback_lane_steps": self.spillback_lane_steps}


# Metric name -> (display label, "lower is better"?)
METRIC_SPEC = [
    ("corridor_travel_time", "corridor travel time (s)", True),
    ("corridor_stops", "corridor stops/veh", True),
    ("network_stops", "network stops/veh", True),
    ("network_total_delay", "total delay (veh-h)", True),
    ("spillback_rate", "spillback rate (%)", True),
    ("throughput", "throughput (veh)", False),
    ("unfinished", "stuck at end (veh)", True),
]


def format_metric(name, value):
    if value != value:  # NaN
        return "n/a"
    if name == "network_total_delay":
        return f"{value / 3600.0:.1f}"     # vehicle-seconds -> vehicle-hours
    if name == "spillback_rate":
        return f"{value * 100:.2f}"
    if name in ("throughput", "unfinished", "corridor_n"):
        return f"{value:.0f}"
    return f"{value:.1f}"
