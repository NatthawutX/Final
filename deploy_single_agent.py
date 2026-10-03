"""Reference for running ONE intersection's controller on its own.

This is the deployment shape the project is aiming at: a controller in the field
loads only `actor_<its own tls_id>.pt`, reads its own local observation, and
decides. No centralized critic, no other intersection's weights, no training
code - the critic exists only during training and is discarded here.

Doubles as a check that the per-agent files `IndependentActors.save_per_agent()`
writes are self-contained: it loads each one standalone and confirms it
reproduces exactly what the full multi-agent model would have chosen.

Works for both action spaces and both families. The action space is read off
the file itself (a cyclic actor ends in 2 units, a phase-selection actor in one
unit per green phase of the largest junction), and the family is found by
looking under models_mappo/ and then models_vdn/.

    python deploy_single_agent.py --run-name MAPPO_independent
    python deploy_single_agent.py --run-name MAPPO_independent_phase
    python deploy_single_agent.py --run-name QMIX_phase
"""
import argparse
import os

import numpy as np
import torch

from mappo_model import MASKED_LOGIT, _mlp, agent_onehot_matrix, load_actor
from sumo_env import env_creator

HIDDEN = (128, 128)
FAMILIES = ("models_mappo", "models_vdn")


def file_act_dim(state):
    """Output size of a standalone actor file: the last Linear layer's rows.

    _mlp stores its layers as "0.", "2.", "4." ... so the highest-numbered
    2-D weight is the output layer.
    """
    layers = [(int(k.split(".")[0]), v.shape[0])
              for k, v in state.items() if k.endswith(".weight") and v.ndim == 2]
    if not layers:
        raise ValueError("not an actor file: no Linear weights found")
    return max(layers)[1]


def action_mode_for(act_dim, max_green_phases):
    """Which action space a network with act_dim outputs was trained for.

    Two outputs means cyclic (extend / advance) and one output per green phase
    of the largest junction means phase selection. The two coincide only on a
    network whose largest junction has exactly two green phases, where a file
    alone cannot say which it is - refuse to guess there rather than run a
    controller in the wrong action space, which would not crash and would
    simply produce worse traffic.
    """
    if act_dim == 2 and max_green_phases == 2:
        raise SystemExit("ambiguous: a 2-output actor on a network whose largest "
                         "junction has 2 green phases could be either action space")
    if act_dim == 2:
        return "cyclic"
    if act_dim == max_green_phases:
        return "phase"
    raise SystemExit(f"actor has {act_dim} outputs; this network needs 2 (cyclic) "
                     f"or {max_green_phases} (phase selection)")


class SingleIntersectionController:
    """What one traffic controller would actually run.

    n_green is how many green phases THIS junction's signal program has. A
    field controller knows that from its own cabinet - it is local
    configuration, not information about any other junction - and under phase
    selection it is required: the action space is sized to the largest
    junction, so a 3-phase junction must never pick the 4th index. Training
    and evaluation mask that index inside the model; a standalone controller
    has to do the same or it is not the controller that was measured.
    """

    def __init__(self, actor_path, obs_dim, n_green=None, action_mode=None,
                 hidden_sizes=HIDDEN):
        state = torch.load(actor_path, map_location="cpu")
        self.act_dim = file_act_dim(state)
        self.net = _mlp(obs_dim, hidden_sizes, self.act_dim)
        self.net.load_state_dict(state)
        self.net.eval()

        self.action_mode = action_mode or ("cyclic" if self.act_dim == 2 else "phase")
        if self.action_mode == "phase":
            if n_green is None:
                raise ValueError(f"{actor_path}: a phase-selection controller needs its "
                                 f"junction's number of green phases")
            if not 1 <= n_green <= self.act_dim:
                raise ValueError(f"{actor_path}: n_green={n_green} but the actor only "
                                 f"has {self.act_dim} outputs")
            self.n_valid = int(n_green)
        else:
            self.n_valid = self.act_dim

    def decide(self, observation):
        """observation -> action.

        cyclic: 0 (extend current green) or 1 (advance a phase).
        phase:  the index of the green phase to show next.
        """
        with torch.no_grad():
            logits = self.net(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0))
            if self.n_valid < self.act_dim:
                logits[..., self.n_valid:] = MASKED_LOGIT
        return int(torch.argmax(logits, dim=-1).item())

    def decide_with_probs(self, observation):
        """decide(), plus the softmax over this junction's own phases.

        The action is the same argmax as decide() - the probabilities are only
        shown to an operator (the console's "AI recommends" mode). For a MAPPO
        actor they are its policy; for a value-based network they are a softmax
        of Q-values, a ranking rather than a probability.
        """
        with torch.no_grad():
            logits = self.net(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0))
            if self.n_valid < self.act_dim:
                logits[..., self.n_valid:] = MASKED_LOGIT
            action = int(torch.argmax(logits, dim=-1).item())
            probs = torch.softmax(logits[0, :self.n_valid], dim=-1).tolist()
        return action, [round(p, 4) for p in probs]


def find_run(run_name):
    """(family dir, run dir) for a run, looking in every model family."""
    hits = [(f, os.path.join(f, run_name)) for f in FAMILIES
            if os.path.isdir(os.path.join(f, run_name, "per_agent"))]
    if not hits:
        raise SystemExit(f"no per-agent actors for {run_name!r} under "
                         f"{' or '.join(FAMILIES)} - was it trained with separate "
                         f"per-intersection networks (MAPPO --actor-mode independent, "
                         f"or VDN/QMIX)?")
    if len(hits) > 1:
        raise SystemExit(f"{run_name!r} exists in more than one family: "
                         f"{[h[1] for h in hits]}")
    return hits[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=True,
                        help="a run with per_agent/ under models_mappo/ or models_vdn/")
    parser.add_argument("--steps", type=int, default=40, help="decision steps to cross-check")
    args = parser.parse_args()

    family, model_dir = find_run(args.run_name)
    per_agent_dir = os.path.join(model_dir, "per_agent")

    probe = torch.load(next(os.path.join(per_agent_dir, f) for f in sorted(os.listdir(per_agent_dir))
                            if f.startswith("actor_")), map_location="cpu")
    act_dim = file_act_dim(probe)

    env = env_creator({
        "net_file": "map.net.xml",
        "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
        "sim_max_time": 3600,
        "action_mode": "cyclic" if act_dim == 2 else "phase",
    })
    mode = action_mode_for(act_dim, env.max_green_phases)
    assert mode == env.action_mode
    agents = env.possible_agents
    obs_dim = env.max_obs_dim

    # what each intersection would run in the field
    controllers = {a: SingleIntersectionController(
        os.path.join(per_agent_dir, f"actor_{a}.pt"), obs_dim,
        n_green=env.n_green_phases[a], action_mode=mode) for a in agents}
    print(f">> {family}/{args.run_name}: action_mode={mode}, {act_dim} outputs")
    print(f">> Loaded {len(controllers)} standalone per-intersection controllers "
          f"({sum(p.numel() for p in next(iter(controllers.values())).net.parameters()):,} "
          f"parameters each)")

    # the full multi-agent model, for cross-checking only - masked exactly as
    # it was in training and evaluation
    full_path = os.path.join(model_dir, "best_actor.pt")
    if not os.path.exists(full_path):
        raise SystemExit(f"{full_path} missing - per_agent/ mirrors the BEST checkpoint, "
                         f"so that is the one to cross-check against")
    full = load_actor(full_path, obs_dim, len(agents), device=torch.device("cpu"))
    full.set_action_mask(env.action_mask_matrix())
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
