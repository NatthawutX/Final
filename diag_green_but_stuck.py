"""Find lanes that hold a green light while their vehicles do not move.

A green light with a standing queue is not automatically a bug - it is the
normal signature of downstream spillback, where the receiving lane is full and
there is physically nowhere to go. This separates that case from a genuine
signalling fault by also reading the state of the lane each green link feeds
into.

For every traffic light, every step, each controlled link whose signal is
G or g is checked. If its incoming lane has halting vehicles and a mean speed
near zero, the event is recorded together with how full the receiving lane is.

    blocked downstream : receiving lane is jammed -> spillback, expected
    receiver has room  : nowhere to go is not the explanation -> suspicious
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

from sumo_env import env_creator
from compare_algorithms import make_always_switch_predict_fn, make_mappo_predict_fn

STOPPED_SPEED = 0.1     # m/s, below this a lane counts as not moving
RECEIVER_FULL = 0.70    # occupancy fraction above which the receiving lane is "jammed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, default=None,
                        help="models_mappo/<run-name> to drive with; omit for the always-switch control")
    parser.add_argument("--route-idx", type=int, default=2)
    parser.add_argument("--seed", type=int, default=10001)
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()

    env = env_creator({
        "net_file": "map.net.xml",
        "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
        "sim_max_time": 3600,
    })
    agents = env.possible_agents

    if args.run_name:
        path = f"models_mappo/{args.run_name}/best_actor.pt"
        predict_fn = make_mappo_predict_fn(path, env, torch.device("cpu"))
        label = args.run_name
    else:
        predict_fn = make_always_switch_predict_fn(env)
        label = "always-switch"

    lane_len = {}

    stuck_blocked = defaultdict(int)   # (tls, lane) -> steps green+stuck, receiver jammed
    stuck_free = defaultdict(int)      # (tls, lane) -> steps green+stuck, receiver had room
    green_steps = defaultdict(int)     # (tls, lane) -> steps that lane held green

    obs, _ = env.reset(seed=args.seed, options={"route_idx": args.route_idx})
    # must be read after reset - __init__ closes the connection it used to parse
    conn = env.conn
    links = {a: conn.trafficlight.getControlledLinks(a) for a in agents}
    steps = 0
    while env.agents:
        obs, _, _, _, _ = env.step(predict_fn(obs))
        steps += 1
        for a in agents:
            try:
                state = conn.trafficlight.getRedYellowGreenState(a)
            except Exception:
                continue
            for idx, link_group in enumerate(links[a]):
                if idx >= len(state) or not link_group:
                    continue
                if state[idx] not in ("G", "g"):
                    continue
                in_lane, out_lane = link_group[0][0], link_group[0][1]
                green_steps[(a, in_lane)] += 1
                try:
                    halting = conn.lane.getLastStepHaltingNumber(in_lane)
                    speed = conn.lane.getLastStepMeanSpeed(in_lane)
                except Exception:
                    continue
                if halting <= 0 or speed > STOPPED_SPEED:
                    continue
                # green, queued, and not moving - is the receiver full?
                try:
                    if out_lane not in lane_len:
                        lane_len[out_lane] = conn.lane.getLength(out_lane)
                    occ = (conn.lane.getLastStepVehicleNumber(out_lane) * 7.5
                           / max(lane_len[out_lane], 1e-6))
                except Exception:
                    occ = 0.0
                if occ >= RECEIVER_FULL:
                    stuck_blocked[(a, in_lane)] += 1
                else:
                    stuck_free[(a, in_lane)] += 1
    env.close()

    keys = set(stuck_blocked) | set(stuck_free)
    rows = sorted(keys, key=lambda k: -(stuck_blocked[k] + stuck_free[k]))

    print(f"\n>> {label}, scenario {args.route_idx}, seed {args.seed}, {steps} decision steps")
    print("=" * 100)
    print(f"{'traffic light':<16}{'incoming lane':<26}{'green':>8}{'stuck':>8}"
          f"{'blocked':>10}{'receiver had room':>20}")
    print("-" * 100)
    for k in rows[:args.top]:
        tls, lane = k
        b, f = stuck_blocked[k], stuck_free[k]
        print(f"{tls:<16}{lane:<26}{green_steps[k]:>8}{b + f:>8}{b:>10}{f:>20}")
    print("=" * 100)
    tot_b = sum(stuck_blocked.values())
    tot_f = sum(stuck_free.values())
    print(f"green-but-stuck lane-steps: {tot_b + tot_f}  "
          f"({tot_b} blocked downstream, {tot_f} with a receiver that had room)")
    if tot_f > tot_b:
        print(">> Most stuck time is NOT explained by downstream blocking - worth a closer look.")
    else:
        print(">> Dominated by downstream blocking, i.e. spillback rather than a signalling fault.")


if __name__ == "__main__":
    main()
