"""
Robustness to imperfect detectors: what the learned controllers do when the
queue counts they are fed are noisy, or when some detectors are dead.

Only the controller's input is corrupted (SumoMultiAgentEnv.sensor_model); the
traffic, the metrics and the reward are untouched. A reading is made once per
lane per simulated second and cached, so a junction and the neighbours it
reports to see the SAME faulty value - as in the deployed system, where a
junction forwards what its own detector measured.

    noise10 / noise30   each count miscounted by a multiplicative Gaussian
                        error (sd 10% / 30%), rounded, never below 0
    dead10 / dead30     10% / 30% of all detector lanes read 0 for the whole
                        episode (which lanes: drawn per episode, seeded)

The reference is always-switch, which uses no detectors at all: the question is
whether a controller running on bad sensors is still worth having over one that
needs none. `clean` must reproduce results_phase.csv exactly, and the script
stops if it does not.

Faults are drawn from their own RNG, seeded from (condition, scenario, seed), so
they never touch the env's RNG (which draws the SUMO seed) and every model sees
the same faults on the same episode.

    py -u eval_sensor_faults.py                 # -> results_sensor.csv, resumable
    py analyze_results.py --csv results_sensor.csv --reference Always-switch
"""
import argparse
import csv
import os
import zlib

import numpy as np
import torch

from compare_algorithms import BASE_SEEDS
from evaluate_metrics import SCENARIO_NAMES, build_method_registry, run_episode
from sumo_env import env_creator

MODELS = ["MAPPO_independent_phase", "QMIX_phase"]
CONDITIONS = {"clean": None, "noise10": ("noise", 0.10), "noise30": ("noise", 0.30),
              "dead10": ("dead", 0.10), "dead30": ("dead", 0.30)}
ROUTES = "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml"
CSV_OUT = "results_sensor.csv"


class FaultyDetectors:
    """env.sensor_model for one episode."""

    def __init__(self, env, kind, level, key):
        self.env, self.kind, self.level = env, kind, level
        self.rng = np.random.default_rng(zlib.crc32(key.encode()))
        self.cache = {}
        self.dead = set()
        if kind == "dead":
            lanes = sorted({l for lanes in env.tls_lanes.values() for l in lanes})
            n = int(round(level * len(lanes)))
            self.dead = set(self.rng.choice(lanes, size=n, replace=False).tolist())

    def __call__(self, lane, raw):
        if lane in self.dead:
            return 0
        if self.kind != "noise":
            return raw
        stamp = (lane, self.env.sim_step)
        if stamp not in self.cache:
            self.cache[stamp] = max(0, int(round(raw * (1.0 + self.level * self.rng.standard_normal()))))
        return self.cache[stamp]


def done_rows(path):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["method"], r["scenario"], int(r["seed"])))
    return done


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
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--csv-out", default=CSV_OUT)
    p.add_argument("--reference-csv", default="results_phase.csv",
                   help="where the clean condition's rows must be found, unchanged")
    args = p.parse_args()
    seeds = BASE_SEEDS[:args.n_seeds]
    os.makedirs("run_logs", exist_ok=True)
    tripinfo = os.path.join("run_logs", "_sensor_tripinfo.xml")

    env = env_creator({"net_file": "map.net.xml", "route_file": ROUTES,
                       "sim_max_time": 3600, "action_mode": "phase"})
    registry = build_method_registry(torch.device("cpu"), n_actions=4)
    done = done_rows(args.csv_out)
    new_file = not os.path.exists(args.csv_out)
    out = open(args.csv_out, "a", newline="")
    w = csv.writer(out)
    if new_file:
        w.writerow(["method", "scenario", "seed", "metric", "value"])

    jobs = [("Always-switch", "clean")] + [(m, c) for m in args.models.split(",")
                                            for c in args.conditions.split(",")]
    for model, cond in jobs:
        label = model if model == "Always-switch" else f"{model}|{cond}"
        predict_fn = registry[model](env)
        print(f">> {label}")
        for si, scen in enumerate(SCENARIO_NAMES):
            for s in seeds:
                if (label, scen, s) in done:
                    continue
                spec = CONDITIONS[cond]
                env.sensor_model = None
                if spec is not None:
                    fault = FaultyDetectors(env, spec[0], spec[1], f"{cond}|{scen}|{s}")
                    env.sensor_model = fault
                m = run_episode(env, predict_fn, si, s, tripinfo)
                env.sensor_model = None
                if cond == "clean":
                    ref = reported(model, scen, s, args.reference_csv)
                    gap = max(abs(m[k] - v) for k, v in ref.items() if k in m and v == v)
                    if gap != 0.0:
                        raise SystemExit(f"{label} {scen}/{s}: clean run differs from "
                                         f"{args.reference_csv} (gap {gap}) - the hook changed something")
                for k, v in m.items():
                    w.writerow([label, scen, s, k, v])
                out.flush()
                print(f"   {scen}/{s}: corridor {m['corridor_travel_time']:.1f} s, "
                      f"delay {m['network_total_delay'] / 3600:.1f} veh-h")
    out.close()
    env.close()
    print(f">> {args.csv_out}")


if __name__ == "__main__":
    main()
