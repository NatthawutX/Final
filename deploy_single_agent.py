"""Reference for running ONE intersection's controller on its own.

This is the deployment shape the project is aiming at: a controller in the field
loads only `actor_<its own tls_id>.pt`, reads its own local observation, and
decides. No centralized critic, no other intersection's weights, no training
code - the critic exists only during training and is discarded here.

Doubles as a check that the per-agent files `IndependentActors.save_per_agent()`
writes are self-contained: it loads each one standalone and confirms it
reproduces exactly what the full multi-agent model would have chosen.

    python deploy_single_agent.py --run-name MAPPO_independent
"""
import argparse
import os

import numpy as np
import torch

from mappo_model import _mlp, agent_onehot_matrix, load_actor
from sumo_env import env_creator

HIDDEN = (128, 128)
ACT_DIM = 2


class SingleIntersectionController:
    """What one traffic controller would actually run."""

    def __init__(self, actor_path, obs_dim, hidden_sizes=HIDDEN, act_dim=ACT_DIM):
        self.net = _mlp(obs_dim, hidden_sizes, act_dim)
        self.net.load_state_dict(torch.load(actor_path, map_location="cpu"))
        self.net.eval()

    def decide(self, observation):
        """observation -> 0 (extend current green) or 1 (advance a phase)."""
        with torch.no_grad():
            logits = self.net(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0))
        return int(torch.argmax(logits, dim=-1).item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=True,
                        help="models_mappo/<run-name>, must have been trained with --actor-mode independent")
    parser.add_argument("--steps", type=int, default=40, help="decision steps to cross-check")
    args = parser.parse_args()

    model_dir = os.path.join("models_mappo", args.run_name)
    per_agent_dir = os.path.join(model_dir, "per_agent")
    if not os.path.isdir(per_agent_dir):
        raise SystemExit(f"no per-agent actors in {per_agent_dir} - was this run trained "
                         f"with --actor-mode independent?")

    env = env_creator({
        "net_file": "map.net.xml",
        "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
        "sim_max_time": 3600,
    })
    agents = env.possible_agents
    obs_dim = env.max_obs_dim

    # what each intersection would run in the field
    controllers = {a: SingleIntersectionController(
        os.path.join(per_agent_dir, f"actor_{a}.pt"), obs_dim) for a in agents}
    print(f">> Loaded {len(controllers)} standalone per-intersection controllers "
          f"({sum(p.numel() for p in next(iter(controllers.values())).net.parameters()):,} "
          f"parameters each)")

    # the full multi-agent model, for cross-checking only
    full_path = os.path.join(model_dir, "best_actor.pt")
    if not os.path.exists(full_path):
        full_path = os.path.join(model_dir, "mappo_actor_final.pt")
    full = load_actor(full_path, obs_dim, len(agents), device=torch.device("cpu"))
    onehot = agent_onehot_matrix(len(agents))

    obs, _ = env.reset(seed=10001, options={"route_idx": 0})
    mismatches = 0
    checked = 0
    for _ in range(args.steps):
        if not env.agents:
            break
        decentralized = {a: controllers[a].decide(obs[a]) for a in agents}

        arr = torch.as_tensor(np.stack([obs[a] for a in agents]), dtype=torch.float32)
        with torch.no_grad():
            central, _ = full.act(arr, onehot, deterministic=True)
        for j, a in enumerate(agents):
            checked += 1
            if decentralized[a] != int(central[j]):
                mismatches += 1

        obs, _, _, _, _ = env.step(decentralized)
    env.close()

    print(f">> Cross-checked {checked} decisions: {mismatches} mismatch(es)")
    if mismatches == 0:
        print(">> Each per-intersection file reproduces the full model exactly - "
              "the controllers are self-contained and deployable independently.")
    else:
        raise SystemExit(">> MISMATCH: the exported per-agent files do not match the full model")


if __name__ == "__main__":
    main()
