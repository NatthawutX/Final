"""
Freeze the network's topology into deploy_topology.json.

In the field this file is not generated - it is written once when the system is
commissioned, and it is the network configuration: which lanes feed which
junction, in which order, who each junction's neighbours are, and where to
reach them. Generating it from sumo_env here is the simulator standing in for
that commissioning step.

It exists as a file rather than as a shared import so that the agent processes
never touch sumo_env. An agent that could import the environment could also
read the whole network's state, and the decentralisation claim would be
unfalsifiable.

The lane ORDER stored here is the load-bearing part. Policies were trained on
lanes sorted by id, and slot i of the observation means "that specific lane".
Regenerating this file against a different network, or with a different sort,
silently permutes every policy's inputs.

    python deploy_topology.py                                   # writes deploy_topology.json
    python deploy_topology.py --run-name QMIX_phase             # any family, either action space

The action space is read off the per-intersection files and recorded here, so
the bridge runs the simulation in the space the controllers were trained for
and a dead controller falls back to "hold the current green" in that space.
"""
import argparse
import json
import os

import sumolib

from deploy_single_agent import FAMILIES, action_mode_for, file_act_dim
from sumo_env import env_creator
import torch

DEFAULT_OUT = "deploy_topology.json"
BRIDGE_PORT = 6000
UDP_PORT_BASE = 6001


def junction_coord(net, tls_id, lanes):
    """Where this traffic light physically is.

    A traffic light's id is usually also its junction's node id, but not
    always: `J0` here controls the junction `cluster4825291422_6425374249`,
    because netconvert names a merged cluster after its members while the
    signal keeps the name it was given. So fall back to the junction its
    controlled lanes actually end at.

    (sumo_env has the same lookup and swallows the failure, which leaves such
    a light with an empty neighbour list. Checked for this network: J0 has no
    signalised neighbour by direct edge anyway, so the observations are
    correct - but on a different network that silent except would drop real
    neighbours from the observation without any warning.)
    """
    try:
        return net.getNode(tls_id).getCoord()
    except KeyError:
        pass
    try:
        node = net.getLane(lanes[0]).getEdge().getToNode()
        return node.getCoord()
    except Exception:
        return 0.0, 0.0


def build(model_dir, net_file, route_file, bridge_host="127.0.0.1", full_model=None):
    first = next((os.path.join(model_dir, f) for f in sorted(os.listdir(model_dir))
                  if f.startswith("actor_")), None) if os.path.isdir(model_dir) else None
    if first is None:
        raise SystemExit(f"no per-intersection actors in {model_dir}")
    act_dim = file_act_dim(torch.load(first, map_location="cpu"))

    env = env_creator({"net_file": net_file, "route_file": route_file,
                       "sim_max_time": 3600,
                       "action_mode": "cyclic" if act_dim == 2 else "phase"})
    action_mode = action_mode_for(act_dim, env.max_green_phases)
    agents = list(env.possible_agents)

    # Real junction coordinates, so the monitoring view is a map of the actual
    # road network rather than an arbitrary graph layout - which matters when
    # the point being demonstrated is that a specific junction went dark and
    # its neighbours noticed.
    net = sumolib.net.readNet(net_file)

    nodes = {}
    for i, tls in enumerate(agents):
        actor = os.path.join(model_dir, f"actor_{tls}.pt")
        if not os.path.exists(actor):
            raise SystemExit(f"missing per-intersection model: {actor}")
        x, y = junction_coord(net, tls, env.tls_lanes[tls])
        nodes[tls] = {
            "lanes": list(env.tls_lanes[tls]),          # already sorted by sumo_env
            "n_lanes": len(env.tls_lanes[tls]),
            "n_green": len(env.tls_phases[tls]["green_indices"]),
            "neighbors": list(env.tls_neighbors[tls]),  # already sorted
            "udp_port": UDP_PORT_BASE + i,
            "model": actor.replace("\\", "/"),
            "x": round(x, 1), "y": round(y, 1),
        }

    topo = {
        "net_file": net_file,
        # which action space the controllers were trained in; the bridge builds
        # its env with it and chooses its fallback by it
        "action_mode": action_mode,
        "act_dim": act_dim,
        # the full multi-agent checkpoint these files were exported from, for
        # deploy_check.py to cross-check against - the same run, not a fixed one
        "full_model": full_model.replace("\\", "/") if full_model else None,
        "max_own_lanes": env.max_own_lanes,
        "max_neighbors": env.max_neighbors,
        "obs_dim": env.max_obs_dim,
        "decision_interval": env.decision_interval,
        "min_green": env.min_green,
        "max_green": env.max_green,
        "yellow_duration": env.yellow_duration,
        "bridge_host": bridge_host,
        "bridge_port": BRIDGE_PORT,
        "agent_order": agents,
        "nodes": nodes,
    }
    env.close()
    return topo


def load(path=DEFAULT_OUT):
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found - run: py deploy_topology.py")
    with open(path) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="MAPPO_independent",
                   help="which trained run's per-intersection actors to deploy")
    p.add_argument("--family", default=None, choices=list(FAMILIES),
                   help="default: whichever family holds --run-name")
    p.add_argument("--checkpoint", default="per_agent", choices=["per_agent", "per_agent_final"],
                   help="per_agent mirrors the BEST checkpoint - the one every "
                        "reported number refers to. per_agent_final is the last "
                        "weights, which are worse.")
    p.add_argument("--net-file", default="map.net.xml")
    p.add_argument("--route-file",
                   default="routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml")
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    family = args.family
    if family is None:
        found = [f for f in FAMILIES if os.path.isdir(os.path.join(f, args.run_name))]
        if len(found) != 1:
            raise SystemExit(f"--run-name {args.run_name!r} found in {found or 'no family'}; "
                             f"pass --family")
        family = found[0]
    run_dir = os.path.join(family, args.run_name)
    model_dir = os.path.join(run_dir, args.checkpoint)
    # per_agent mirrors best_actor.pt; per_agent_final mirrors the final weights
    final_name = "qnet_final.pt" if family == "models_vdn" else "mappo_actor_final.pt"
    full_model = os.path.join(run_dir, "best_actor.pt" if args.checkpoint == "per_agent"
                              else final_name)
    topo = build(model_dir, args.net_file, args.route_file, full_model=full_model)

    with open(args.out, "w") as f:
        json.dump(topo, f, indent=2)

    print(f">> {args.out}: {len(topo['nodes'])} intersections, obs_dim {topo['obs_dim']}, "
          f"action_mode={topo['action_mode']} ({topo['act_dim']} outputs)")
    print(f">> models from {model_dir}")
    for tls, n in topo["nodes"].items():
        print(f"   {tls:<12} {n['n_lanes']} lanes, {n['n_green']} green phases, "
              f"{len(n['neighbors'])} neighbour(s), udp :{n['udp_port']}")


if __name__ == "__main__":
    main()
