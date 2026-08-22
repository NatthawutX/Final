"""Dump the state around a green-but-stationary lane to find what blocks it.

The candidates are:
  the junction itself is occupied  - a vehicle that entered on an earlier phase
                                     has not cleared, so nobody may enter
  the receiving lane is full       - ordinary spillback
  the lane's own leader is waiting - it wants a movement that is not green,
                                     or is yielding to conflicting traffic

Prints the first sustained event it finds, with the leader vehicle's speed, the
occupancy of the internal (via) lane it must cross, and the occupancy of the
receiving lane and the one after it.
"""
import argparse

import torch

from sumo_env import env_creator
from compare_algorithms import make_mappo_predict_fn, make_always_switch_predict_fn

SLOT = 7.5


def occ(conn, lane, cache):
    if lane not in cache:
        try:
            cache[lane] = conn.lane.getLength(lane)
        except Exception:
            cache[lane] = 1.0
    try:
        return conn.lane.getLastStepVehicleNumber(lane) * SLOT / max(cache[lane], 1e-6)
    except Exception:
        return float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tls", type=str, default="257287343")
    parser.add_argument("--lane", type=str, default="-790517004_0")
    parser.add_argument("--run-name", type=str, default="MAPPO_mixed")
    parser.add_argument("--route-idx", type=int, default=2)
    parser.add_argument("--seed", type=int, default=10001)
    parser.add_argument("--events", type=int, default=3)
    args = parser.parse_args()

    env = env_creator({"net_file": "map.net.xml",
                       "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
                       "sim_max_time": 3600})
    agents = env.possible_agents
    predict_fn = (make_mappo_predict_fn(f"models_mappo/{args.run_name}/best_actor.pt", env,
                                        torch.device("cpu"))
                  if args.run_name else make_always_switch_predict_fn(env))

    obs, _ = env.reset(seed=args.seed, options={"route_idx": args.route_idx})
    conn = env.conn
    links = conn.trafficlight.getControlledLinks(args.tls)
    my_links = [(i, g[0]) for i, g in enumerate(links) if g and g[0][0] == args.lane]
    cache = {}
    shown = 0

    print(f">> watching {args.tls} / {args.lane}, links {[i for i, _ in my_links]}")
    while env.agents and shown < args.events:
        obs, _, _, _, _ = env.step(predict_fn(obs))
        state = conn.trafficlight.getRedYellowGreenState(args.tls)
        greens = [i for i, _ in my_links if i < len(state) and state[i] in ("G", "g")]
        if not greens:
            continue
        halting = conn.lane.getLastStepHaltingNumber(args.lane)
        speed = conn.lane.getLastStepMeanSpeed(args.lane)
        if halting <= 0 or speed > 0.1:
            continue

        vids = conn.lane.getLastStepVehicleIDs(args.lane)
        print(f"\n--- stuck event {shown + 1} (sim step {env.sim_step}) ---")
        print(f"  signal state        : {state}   green links from this lane: {greens}")
        print(f"  lane                : {len(vids)} vehicles, halting {halting}, mean speed {speed:.3f} m/s")
        print(f"  lane occupancy      : {occ(conn, args.lane, cache):.2f}")

        if vids:
            leader = vids[-1]  # closest to the stop line
            try:
                print(f"  leader {leader}: speed {conn.vehicle.getSpeed(leader):.2f} "
                      f"lanePos {conn.vehicle.getLanePosition(leader):.1f} "
                      f"waiting {conn.vehicle.getWaitingTime(leader):.0f}s "
                      f"next-route-edge {conn.vehicle.getRoute(leader)[min(conn.vehicle.getRouteIndex(leader) + 1, len(conn.vehicle.getRoute(leader)) - 1)]}")
            except Exception as e:
                print(f"  leader query failed: {e}")

        for i, (inc, out, via) in my_links:
            print(f"  link {i}: -> {out}")
            print(f"      via (junction) lane {via}: occupancy {occ(conn, via, cache):.2f}")
            print(f"      receiving lane      {out}: occupancy {occ(conn, out, cache):.2f}, "
                  f"halting {conn.lane.getLastStepHaltingNumber(out)}, "
                  f"speed {conn.lane.getLastStepMeanSpeed(out):.2f}")
        shown += 1

    env.close()


if __name__ == "__main__":
    main()
