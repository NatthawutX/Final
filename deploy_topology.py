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

    python deploy_topology.py                       # writes deploy_topology.json
    python deploy_topology.py --run-name VDN        # point at a different family
"""
import argparse
import json
import os

import sumolib

from sumo_env import env_creator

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


def build(model_dir, net_file, route_file, bridge_host="127.0.0.1"):
    env = env_creator({"net_file": net_file, "route_file": route_file,
                       "sim_max_time": 3600})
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
    p.add_argument("--family", default="models_mappo", choices=["models_mappo", "models_vdn"])
    p.add_argument("--checkpoint", default="per_agent", choices=["per_agent", "per_agent_final"],
                   help="per_agent mirrors the BEST checkpoint - the one every "
                        "reported number refers to. per_agent_final is the last "
                        "weights, which are worse.")
    p.add_argument("--net-file", default="map.net.xml")
    p.add_argument("--route-file",
                   default="routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml")
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    model_dir = os.path.join(args.family, args.run_name, args.checkpoint)
    topo = build(model_dir, args.net_file, args.route_file)

    with open(args.out, "w") as f:
        json.dump(topo, f, indent=2)

    print(f">> {args.out}: {len(topo['nodes'])} intersections, obs_dim {topo['obs_dim']}")
    print(f">> models from {model_dir}")
    for tls, n in topo["nodes"].items():
        print(f"   {tls:<12} {n['n_lanes']} lanes, {n['n_green']} green phases, "
              f"{len(n['neighbors'])} neighbour(s), udp :{n['udp_port']}")


if __name__ == "__main__":
    main()
