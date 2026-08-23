"""Does a trained policy actually USE its observation, or has it collapsed?

Motivation: the lane-order bug (see git log) permuted observation features per
process, yet IA2C's evaluation scores reproduced exactly across processes. That
is only possible if its actions barely depend on the observation. If a policy
has collapsed to a near-constant action it is effectively a fixed-time
controller wearing an RL costume - and any "win" it scores over a real policy
says nothing about learning.

Two measurements per model, over one episode:
  action balance  - how often each action is chosen. ~100%/0% = collapsed.
  obs sensitivity - fraction of decisions whose action FLIPS when the agent's
                    own queue-length features are randomly permuted. ~0% means
                    the policy ignores its own queues.
"""
import argparse

import numpy as np
import torch

from sumo_env import env_creator

env_config = {
    "net_file": "map.net.xml",
    "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
    "sim_max_time": 3600,
}


def analyze(name, predict_batch, env, n_own_lanes, rng):
    """predict_batch: (obs_array [n_agents, obs_dim]) -> action array [n_agents]"""
    agents = env.possible_agents
    obs, _ = env.reset(seed=10001, options={"route_idx": 0})

    action_counts = np.zeros(2, dtype=np.int64)
    flips = 0
    total = 0

    while env.agents:
        arr = np.stack([obs[a] for a in agents], axis=0)
        act = predict_batch(arr)

        # same observations, but each agent's own-lane queue block shuffled
        perm_arr = arr.copy()
        for row in range(perm_arr.shape[0]):
            block = perm_arr[row, :n_own_lanes]
            perm_arr[row, :n_own_lanes] = rng.permutation(block)
        act_perm = predict_batch(perm_arr)

        flips += int(np.sum(act != act_perm))
        total += len(agents)
        for a in act:
            action_counts[int(a)] += 1

        obs, rew, te, tr, _ = env.step({agents[j]: int(act[j]) for j in range(len(agents))})

    share0 = action_counts[0] / action_counts.sum()
    print(f"\n=== {name} ===")
    print(f"  action balance : extend={share0*100:5.1f}%   switch={(1-share0)*100:5.1f}%")
    print(f"  obs sensitivity: {flips/total*100:5.1f}% of decisions flip when own queues are permuted")
    if min(share0, 1 - share0) < 0.02:
        print("  >> COLLAPSED: essentially a constant action, not a learned controller")
    elif flips / total < 0.02:
        print("  >> INSENSITIVE: actions barely depend on this agent's own queues")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sb3", type=str, default="PPO,A2C,DQN,QRDQN")
    parser.add_argument("--mappo", type=str, default="")
    args = parser.parse_args()

    rng = np.random.default_rng(0)

    for algo in [a.strip() for a in args.sb3.split(",") if a.strip()]:
        import os
        path = None
        for c in ("best_model.zip", f"{algo}_final.zip"):
            p = os.path.join(f"models_sb3/{algo}", c)
            if os.path.exists(p):
                path = p
                break
        if not path:
            print(f"\n=== {algo} === (no model found)")
            continue

        from stable_baselines3 import PPO, DQN, A2C
        from sb3_contrib import QRDQN
        model = {"PPO": PPO, "DQN": DQN, "A2C": A2C, "QRDQN": QRDQN}[algo].load(path)

        env = env_creator(env_config)

        def predict_batch(arr, _m=model):
            return np.array([int(_m.predict(row, deterministic=True)[0]) for row in arr])

        analyze(f"{algo}  ({path})", predict_batch, env, env.max_own_lanes, rng)
        env.close()

    for run_name in [r.strip() for r in args.mappo.split(",") if r.strip()]:
        import os
        from mappo_model import agent_onehot_matrix, load_actor
        # Searches both families: a VDN/QMIX checkpoint has the identical
        # network layout and is read the same way (argmax over the outputs),
        # so the collapse test applies to it unchanged.
        path = None
        for d in (f"models_mappo/{run_name}", f"models_vdn/{run_name}"):
            for c in ("best_actor.pt", "mappo_actor_final.pt", "qnet_final.pt"):
                p = os.path.join(d, c)
                if os.path.exists(p):
                    path = p
                    break
            if path:
                break
        if not path:
            print(f"\n=== {run_name} === (no model found)")
            continue

        env = env_creator(env_config)
        n = len(env.possible_agents)
        # works for both the shared and per-intersection actor layouts
        actor = load_actor(path, env.max_obs_dim, n)
        ids = agent_onehot_matrix(n)

        def predict_batch(arr, _a=actor, _i=ids):
            with torch.no_grad():
                logits = _a(torch.as_tensor(arr, dtype=torch.float32), _i)
            return torch.argmax(logits, dim=-1).numpy()

        analyze(f"{run_name}  ({path})", predict_batch, env, env.max_own_lanes, rng)
        env.close()


if __name__ == "__main__":
    main()
