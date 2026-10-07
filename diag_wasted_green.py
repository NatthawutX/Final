"""How often is green shown to an empty approach while another one waits?

The measurement behind the action-space finding. The cyclic action space
(extend, or advance to the NEXT phase) cannot skip an approach with no traffic,
so a controller must show it green for at least one decision every time the
cycle reaches it. Phase selection can skip it.

For every agent-decision this records whether the green phase has NO vehicles
on its incoming lanes at all (moving or halted - a green discharging a moving
platoon is doing its job and is not counted), and whether, at that moment,
another phase at the same junction has a queue. The second share is capacity
that phase selection can recover and the cyclic space cannot.

Three episodes per controller (one per scenario, BASE_SEED 10001), so read it
as a mechanism check, not as a result to test for significance.

    py diag_wasted_green.py              # writes results_wasted_green.csv
    py diag_wasted_green.py --suffix _300k_fix --csv-out results_wasted_green_fix.csv
"""
import argparse
import collections
import csv
import os

import torch

from compare_algorithms import make_always_switch_predict_fn, make_mappo_predict_fn
from sumo_env import env_creator

ROUTES = "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml"
SEED = 10001
CPU = torch.device("cpu")

def controllers(suffix=""):
    """(label, action_mode, factory). `suffix` picks another training run of
    the same three models, e.g. "_300k_fix" for MAPPO_independent_300k_fix."""
    def learned(path):
        return lambda e: make_mappo_predict_fn(path, e, CPU)
    return [
        ("Always-switch", "cyclic", make_always_switch_predict_fn),
        ("MAPPO_independent" + suffix, "cyclic",
         learned(f"models_mappo/MAPPO_independent{suffix}/best_actor.pt")),
        ("MAPPO_independent_phase" + suffix, "phase",
         learned(f"models_mappo/MAPPO_independent_phase{suffix}/best_actor.pt")),
        ("QMIX_phase" + suffix, "phase",
         learned(f"models_vdn/QMIX_phase{suffix}/best_actor.pt")),
    ]


def phase_demand(env, agent):
    """(vehicles present, vehicles halted) on the lanes each green phase serves."""
    out = {}
    for g, movements in env.tls_phase_links[agent].items():
        lanes = {m[0] for m in movements}
        out[g] = (sum(env.conn.lane.getLastStepVehicleNumber(l) for l in lanes),
                  sum(env.conn.lane.getLastStepHaltingNumber(l) for l in lanes))
    return out


def measure(action_mode, factory):
    env = env_creator({"route_file": ROUTES, "reward_mode": "local",
                       "action_mode": action_mode})
    predict = factory(env)
    c = collections.Counter()
    for route_idx in range(len(env.route_files)):
        obs, _ = env.reset(seed=SEED, options={"route_idx": route_idx})
        while env.agents:
            for a in env.agents:
                ph = env.tls_phases[a]
                cur = ph["green_indices"][ph["current_green_idx"]]
                d = phase_demand(env, a)
                c["decisions"] += 1
                if d.get(cur, (0, 0))[0] == 0:
                    c["empty"] += 1
                    if max((h for g, (_, h) in d.items() if g != cur), default=0) > 0:
                        c["empty_while_queued"] += 1
            obs, *_ = env.step(predict(obs))
    env.close()
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suffix", default="", help="run-name suffix of the three learned models")
    p.add_argument("--csv-out", default="results_wasted_green.csv")
    args = p.parse_args()
    rows = []
    for label, mode, factory in controllers(args.suffix):
        c = measure(mode, factory)
        n = c["decisions"]
        rows.append((label, mode, n, 100 * c["empty"] / n, 100 * c["empty_while_queued"] / n))
        print(f"{label:<26}{mode:<8} green on an empty phase {rows[-1][3]:5.1f}%   "
              f"...while another phase had a queue {rows[-1][4]:5.1f}%   ({n} decisions)")
    with open(args.csv_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller", "action_mode", "decisions", "pct_green_empty",
                    "pct_green_empty_while_queued"])
        w.writerows(rows)
    print(f">> {args.csv_out}")


if __name__ == "__main__":
    main()
