"""
Assert that the deployment path reproduces the training path exactly.

Two things have to hold before the distributed controller means anything, and
both fail silently if broken - the traffic just gets slightly worse, which is
indistinguishable from noise:

  1. deploy_protocol.build_observation, fed only raw field quantities, must
     produce bit-for-bit the same 13 floats as sumo_env._compute_observation.
     If it drifts, every agent is acting on a subtly wrong input.

  2. The per-intersection actor files must choose the same actions as the full
     multi-agent model. deploy_single_agent.py already checks this for the
     model; this checks it through the protocol as well, so an error in
     normalisation or in lane ordering cannot hide behind a correct model.

    python deploy_check.py
    python deploy_check.py --steps 200
"""
import argparse

import numpy as np
import torch

import deploy_protocol as proto
from deploy_topology import load
from mappo_model import agent_onehot_matrix, load_actor
from deploy_single_agent import SingleIntersectionController
from sumo_env import env_creator


def gather_raw(env, tls, topo):
    """Exactly what a cabinet at `tls` would know about itself: a halting count
    per lane, its own phase index, and how long that phase has been up."""
    conn = env.conn
    node = topo["nodes"][tls]
    queues = [conn.lane.getLastStepHaltingNumber(l) for l in node["lanes"]]
    ph = env.tls_phases[tls]
    return queues, ph["current_green_idx"], node["n_green"], ph["time_since_last_change"]


def gather_neighbor_report(env, tls, topo):
    """What `tls` broadcasts about itself to its neighbours: three numbers."""
    conn = env.conn
    node = topo["nodes"][tls]
    total = sum(conn.lane.getLastStepHaltingNumber(l) for l in node["lanes"])
    avg = total / max(1, len(node["lanes"]))
    ph = env.tls_phases[tls]
    return proto.neighbor_features(avg, ph["current_green_idx"], node["n_green"],
                                   ph["time_since_last_change"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--seed", type=int, default=10001)
    p.add_argument("--route-idx", type=int, default=2)
    p.add_argument("--topology", default="deploy_topology.json")
    args = p.parse_args()

    topo = load(args.topology)
    max_own, max_nbr = topo["max_own_lanes"], topo["max_neighbors"]

    import sumo_env

    action_mode = topo.get("action_mode", "cyclic")
    env = env_creator({"net_file": topo["net_file"],
                       "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
                       "sim_max_time": 3600,
                       "action_mode": action_mode})
    agents = list(env.possible_agents)
    assert proto.MAX_GREEN == float(env.max_green), \
        f"MAX_GREEN drift: protocol {proto.MAX_GREEN} vs env {env.max_green}"
    assert proto.NEIGHBOR_FEATURES == sumo_env.NEIGHBOR_FEATURES

    # the standalone controllers, one file each - what the field would run
    ctrls = {t: SingleIntersectionController(topo["nodes"][t]["model"], topo["obs_dim"],
                                             n_green=topo["nodes"][t]["n_green"],
                                             action_mode=action_mode)
             for t in agents}
    # The full model of the SAME run the topology was built from. This used to
    # be hardcoded to MAPPO_independent, so checking any other deployment
    # compared its files against the wrong model.
    full_path = topo.get("full_model")
    if not full_path:
        raise SystemExit("topology has no full_model - rebuild it with deploy_topology.py")
    full = load_actor(full_path, topo["obs_dim"], len(agents), device=torch.device("cpu"))
    full.set_action_mask(env.action_mask_matrix())
    print(f">> checking {topo['nodes'][agents[0]]['model'].rsplit('/', 2)[0]} "
          f"against {full_path}, action_mode={action_mode}")
    onehot = agent_onehot_matrix(len(agents))

    obs_dict, _ = env.reset(seed=args.seed, options={"route_idx": args.route_idx})

    obs_mismatch = act_mismatch = 0
    worst_delta = 0.0
    checked = 0

    for step in range(args.steps):
        if not env.agents:
            break

        # every junction broadcasts its own three numbers
        reports = {t: gather_neighbor_report(env, t, topo) for t in agents}

        rebuilt = {}
        for t in agents:
            node = topo["nodes"][t]
            queues, phase, n_green, since = gather_raw(env, t, topo)
            own = proto.own_features(queues, phase, n_green, since, max_own)
            # each agent only ever reads the reports of ITS OWN neighbours
            mine = {n: reports[n] for n in node["neighbors"]}
            rebuilt[t] = np.array(
                proto.build_observation(own, mine, node["neighbors"], max_own, max_nbr),
                dtype=np.float32)

            delta = float(np.max(np.abs(rebuilt[t] - obs_dict[t])))
            worst_delta = max(worst_delta, delta)
            if delta > 1e-6:
                obs_mismatch += 1
                if obs_mismatch <= 3:
                    print(f"  !! obs mismatch at {t}, step {step}, max delta {delta:.6g}")
                    print(f"     protocol {np.array2string(rebuilt[t], precision=4)}")
                    print(f"     env      {np.array2string(obs_dict[t], precision=4)}")

        # decentralised decisions, from the rebuilt observations
        actions = {t: ctrls[t].decide(rebuilt[t]) for t in agents}

        arr = torch.as_tensor(np.stack([obs_dict[t] for t in agents]), dtype=torch.float32)
        with torch.no_grad():
            central, _ = full.act(arr, onehot, deterministic=True)
        for j, t in enumerate(agents):
            checked += 1
            if actions[t] != int(central[j]):
                act_mismatch += 1

        obs_dict, _, _, _, _ = env.step(actions)

    env.close()

    print(f"\n>> {checked} agent-steps checked over {step + 1} decision steps")
    print(f">> observation rebuild : {obs_mismatch} mismatches, "
          f"worst element delta {worst_delta:.3g}")
    print(f">> action agreement    : {act_mismatch} mismatches vs the full model")

    if obs_mismatch or act_mismatch:
        raise SystemExit(">> FAILED - the deployment path does not reproduce training")
    print(">> PASS - raw field readings reconstruct the exact training observation, "
          "and the standalone per-intersection files reproduce the full model.")


if __name__ == "__main__":
    main()
