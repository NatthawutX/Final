"""
Load a trained MAPPO actor and run it in SUMO (optionally with --gui) for
visual inspection, mirroring evaluate_sb3.py's role for the IPPO models.
Only the actor is loaded - the centralized critic is a training-time-only
component and is never needed for decentralized execution.

Usage:
    python evaluate_mappo.py --gui --run-name MAPPO_mixed
    python evaluate_mappo.py --gui --run-name MAPPO_independent --route-idx 2
"""
import argparse
import os
import time

import numpy as np
import torch

from sumo_env import env_creator
from mappo_model import agent_onehot_matrix, load_actor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true", help="Run SUMO with GUI to visualize the agents")
    parser.add_argument("--episodes", type=int, default=1, help="Number of simulation episodes to run")
    parser.add_argument("--run-name", type=str, default=None,
                         help="Which models_mappo/<run-name>/ to load, e.g. MAPPO_independent or "
                              "MAPPO_mixed. Prefer this - it names the run directly. Note the bare "
                              "'MAPPO' directory holds a pre-2026-08-21 model trained on the old "
                              "reward and a buggy observation layout; do not use it.")
    parser.add_argument("--reward-mode", type=str, default="local", choices=["local", "team", "mixed"],
                         help="Legacy fallback, used only when --run-name is omitted.")
    parser.add_argument("--deterministic", action="store_true", default=True,
                         help="Greedy action selection (default: on)")
    parser.add_argument("--route-idx", type=int, default=None,
                         help="Force a specific scenario (0=morning, 1=midday, 2=evening); default: random each episode")
    args = parser.parse_args()

    if args.run_name:
        algo_dir = args.run_name
    else:
        algo_dir = "MAPPO" if args.reward_mode == "local" else f"MAPPO_{args.reward_mode}"
    models_dir = os.path.join("models_mappo", algo_dir)
    actor_path = os.path.join(models_dir, "best_actor.pt")
    if not os.path.exists(actor_path):
        actor_path = os.path.join(models_dir, "mappo_actor_final.pt")
    if not os.path.exists(actor_path):
        print(f"Error: Could not find a trained MAPPO actor under '{models_dir}'. Train it first with train_mappo.py.")
        return

    env = env_creator({
        "net_file": "map.net.xml",
        "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
        "use_gui": args.gui,
        "sim_max_time": 3600,
    })

    agents = env.possible_agents
    n_agents = len(agents)
    obs_dim = env.max_obs_dim

    device = torch.device("cpu")
    print(f"\n>> Loading MAPPO actor from '{actor_path}'...")
    # load_actor infers the layout (shared vs per-intersection) from the file
    actor = load_actor(actor_path, obs_dim, n_agents, device=device)
    print(f">> Layout: {type(actor).__name__}")

    agent_ids = agent_onehot_matrix(n_agents, device=device)

    print("\n>> Starting Simulation... Press Ctrl+C in terminal to stop.")
    try:
        for ep in range(args.episodes):
            print(f"--- Starting Episode {ep + 1}/{args.episodes} ---")
            options = {"route_idx": args.route_idx} if args.route_idx is not None else None
            obs_dict, _ = env.reset(options=options)
            total_reward = 0.0
            steps = 0

            while env.agents:
                obs_arr = np.stack([obs_dict[a] for a in agents], axis=0)
                obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=device)
                with torch.no_grad():
                    actions_t, _ = actor.act(obs_t, agent_ids, deterministic=args.deterministic)
                actions = {agents[j]: int(actions_t[j].item()) for j in range(n_agents)}

                obs_dict, rewards, terms, truncs, infos = env.step(actions)
                total_reward += sum(rewards.values())
                steps += 1

                if args.gui:
                    time.sleep(0.01)

            print(f">> Episode {ep + 1} finished! Total Steps: {steps}, Total Reward: {total_reward:.2f}\n")
    except KeyboardInterrupt:
        print("\n>> Simulation stopped by user.")
    finally:
        env.close()
        print(">> Environment closed successfully.")


if __name__ == "__main__":
    main()
