"""
Per-junction results: where in the network the learned controllers gain or lose.

The network-wide metrics average over ten junctions, only two of which
(257288852, 269822794) have field-counted demand; the other eight run on
synthetic demand. This splits the delay by junction so the two calibrated ones
can be read on their own.

SUMO's edgeData output gives each edge's total time loss and waiting time over
the hour; a junction's figure is the sum over its incoming edges (the approaches
its detectors watch, env.tls_lanes). Each episode is played through
evaluate_metrics.run_episode, and its network metrics must still equal the
results_phase.csv row - edgeData is write-only output, and that is checked.

    py -u eval_per_junction.py        # -> results_junction.csv, resumable
"""
import argparse
import csv
import os
import xml.etree.ElementTree as ET

import torch

from compare_algorithms import BASE_SEEDS
from evaluate_metrics import SCENARIO_NAMES, build_method_registry, run_episode
from sumo_env import env_creator

METHODS = ["Always-switch", "MAPPO_independent_phase", "QMIX_phase", "MaxPressure"]
ROUTES = "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml"
CSV_OUT = "results_junction.csv"
WORK = "run_logs"


def reported(method, scenario, seed, path="results_phase.csv"):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == method and r["scenario"] == scenario and int(r["seed"]) == seed:
                out[r["metric"]] = float(r["value"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--csv-out", default=CSV_OUT)
    p.add_argument("--reference-csv", default="results_phase.csv",
                   help="where each episode's network metrics must be found, unchanged")
    args = p.parse_args()
    seeds = BASE_SEEDS[:args.n_seeds]
    os.makedirs(WORK, exist_ok=True)
    add = os.path.join(WORK, "_junction_edgedata.add.xml")
    edge_out = os.path.join(WORK, "_junction_edgedata.xml")
    with open(add, "w") as f:
        f.write('<additional>\n    <edgeData id="junction" file="_junction_edgedata.xml" '
                'begin="0" end="3600"/>\n</additional>\n')

    env = env_creator({"net_file": "map.net.xml", "route_file": ROUTES, "sim_max_time": 3600,
                       "action_mode": "phase", "extra_sumo_args": ["--additional-files", add]})
    approaches = {t: sorted({ln.rsplit("_", 1)[0] for ln in lanes})
                  for t, lanes in env.tls_lanes.items()}
    registry = build_method_registry(torch.device("cpu"), n_actions=4)

    done = set()
    if os.path.exists(args.csv_out):
        with open(args.csv_out, newline="") as f:
            done = {(r["method"], r["scenario"], int(r["seed"])) for r in csv.DictReader(f)}
    new_file = not os.path.exists(args.csv_out)
    out = open(args.csv_out, "a", newline="")
    w = csv.writer(out)
    if new_file:
        w.writerow(["method", "scenario", "seed", "tls", "metric", "value"])

    for method in args.methods.split(","):
        predict_fn = registry[method](env)
        print(f">> {method}")
        for si, scen in enumerate(SCENARIO_NAMES):
            for s in seeds:
                if (method, scen, s) in done:
                    continue
                if os.path.exists(edge_out):
                    os.remove(edge_out)
                m = run_episode(env, predict_fn, si, s, os.path.join(WORK, "_junction_tripinfo.xml"))
                ref = reported(method, scen, s, args.reference_csv)
                gap = max(abs(m[k] - v) for k, v in ref.items() if k in m and v == v)
                if gap != 0.0:
                    raise SystemExit(f"{method} {scen}/{s}: differs from {args.reference_csv} "
                                     f"(gap {gap}) - the edgeData output changed the simulation")
                edges = {}
                for el in ET.parse(edge_out).getroot().iter("edge"):
                    edges[el.get("id")] = el
                for tls, apps in approaches.items():
                    tot = {"time_loss": 0.0, "waiting_time": 0.0, "entered": 0.0}
                    for e in apps:
                        el = edges.get(e)
                        if el is None:
                            continue
                        tot["time_loss"] += float(el.get("timeLoss", 0))
                        tot["waiting_time"] += float(el.get("waitingTime", 0))
                        tot["entered"] += float(el.get("entered", 0))
                    for k, v in tot.items():
                        w.writerow([method, scen, s, tls, k, v])
                out.flush()
                print(f"   {scen}/{s} ok")
    out.close()
    env.close()
    print(f">> {args.csv_out}")


if __name__ == "__main__":
    main()
