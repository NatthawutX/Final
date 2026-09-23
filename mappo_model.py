"""
Shared actor/critic network definitions for the custom MAPPO implementation
(train_mappo.py / evaluate_mappo.py).

Architecture (standard CTDE MAPPO, e.g. Yu et al. 2021 "The Surprising
Effectiveness of PPO in Cooperative Multi-Agent Games"):
  - Actor: decentralized. One shared-weight network, input = agent's own
    local observation (+ agent-id one-hot so a shared policy can still
    specialize per intersection). Used at both train and deploy time.
  - Critic: centralized. One shared-weight network, input = global state()
    (+ agent-id one-hot). Sees the whole network's state during TRAINING
    only - it is discarded at deployment, so decentralized execution still
    holds (each traffic light only ever acts on its own local observation).
"""
import os

import torch
import torch.nn as nn
from torch.distributions import Categorical


def _mlp(in_dim, hidden_sizes, out_dim, activation=nn.Tanh):
    layers = []
    prev = in_dim
    for h in hidden_sizes:
        layers.append(nn.Linear(prev, h))
        layers.append(activation())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


# Finite stand-in for -inf: masked_fill with -inf makes Categorical produce
# NaNs the moment an entire row is masked, and a bug elsewhere should surface as
# a visibly wrong action rather than as NaNs spreading through the loss.
MASKED_LOGIT = -1e9


class _ActionMaskMixin:
    """Per-junction action mask, applied to whatever forward() produces.

    The junctions on this network have 3 or 4 green phases. Under
    action_mode="phase" the action space is sized to the largest so the batched
    action tensors stay rectangular, which leaves the last action invalid at a
    3-phase junction. That is a fixed property of the junction, not of the
    traffic state, so the mask is handed to the model once and kept as a buffer
    instead of being carried through the rollout alongside every observation.

    Masking the OUTPUT rather than filtering afterwards is what keeps the rest
    of the algorithm honest: an invalid action cannot be sampled, so it never
    enters a log-prob, an entropy term, an argmax, or the mixer.

    The buffer is non-persistent on purpose - it must not enter state_dict, or
    checkpoints from before this existed would fail to load and every saved
    actor would carry a copy of network geometry it can rederive.
    """

    def set_action_mask(self, mask):
        """mask: (n_agents, act_dim) boolean, rows in possible_agents order.

        Placed on the module's own device rather than wherever the caller built
        it, so this is safe to call before or after .to(device) - indexing a CPU
        mask with CUDA indices raises, and the call order is easy to get wrong.
        """
        t = torch.as_tensor(mask, dtype=torch.bool)
        try:
            t = t.to(next(self.parameters()).device)
        except StopIteration:      # a module with no parameters yet
            pass
        if hasattr(self, "action_mask"):
            self.action_mask = t
        else:
            self.register_buffer("action_mask", t, persistent=False)

    def _apply_action_mask(self, out, agent_onehot):
        mask = getattr(self, "action_mask", None)
        if mask is None or agent_onehot is None:
            return out
        return out.masked_fill(~mask[agent_onehot.argmax(dim=-1)], MASKED_LOGIT)


class _PolicyBase(nn.Module):
    """Sampling/eval behaviour shared by both actor layouts. Subclasses only
    need to implement forward(obs, agent_onehot) -> logits."""

    def distribution(self, obs, agent_onehot=None):
        return Categorical(logits=self.forward(obs, agent_onehot))

    def act(self, obs, agent_onehot=None, deterministic=False):
        dist = self.distribution(obs, agent_onehot)
        if deterministic:
            action = torch.argmax(dist.logits, dim=-1)
        else:
            action = dist.sample()
        logprob = dist.log_prob(action)
        return action, logprob


class Actor(_ActionMaskMixin, _PolicyBase):
    """Shared-weight actor: ONE network for every intersection, told which one
    it is acting for by an agent-id one-hot appended to the observation.

    Sample-efficient, since every intersection's experience trains the same
    weights - but it is one brain wearing ten name tags, and deployment ships a
    single model that all intersections must run."""

    def __init__(self, obs_dim, n_agents, act_dim=2, hidden_sizes=(128, 128), use_agent_id=True):
        super().__init__()
        self.use_agent_id = use_agent_id
        self.act_dim = act_dim
        in_dim = obs_dim + (n_agents if use_agent_id else 0)
        self.body = _mlp(in_dim, hidden_sizes, act_dim)

    def forward(self, obs, agent_onehot=None):
        x = torch.cat([obs, agent_onehot], dim=-1) if self.use_agent_id else obs
        return self._apply_action_mask(self.body(x), agent_onehot)  # (B, act_dim)


class PerAgentMLPs(_ActionMaskMixin, nn.Module):
    """N fully separate MLPs, one per intersection, routed by agent-id one-hot.

    Holds no assumption about what the outputs mean - MAPPO reads them as
    action logits (IndependentActors below), VDN/QMIX read them as per-agent
    Q-values (vdn_model.AgentQNetworks). Both share the same routing and the
    same per-intersection export, which is what makes a VDN controller
    deployable through exactly the same path as a MAPPO one.

    The submodule list is named `actors` for checkpoint compatibility: models
    trained before this class was factored out store their weights under
    "actors.<i>.", and load_actor() distinguishes the two actor layouts by
    that prefix.
    """

    def __init__(self, obs_dim, n_agents, out_dim=2, hidden_sizes=(128, 128)):
        super().__init__()
        self.n_agents = n_agents
        self.out_dim = out_dim
        self.actors = nn.ModuleList(
            [_mlp(obs_dim, hidden_sizes, out_dim) for _ in range(n_agents)])

    def forward(self, obs, agent_onehot=None):
        if agent_onehot is None:
            raise ValueError(f"{type(self).__name__} needs agent_onehot to route "
                             f"each row to the right per-intersection network")
        idx = agent_onehot.argmax(dim=-1)
        out = torch.empty(obs.shape[0], self.out_dim,
                          device=obs.device, dtype=obs.dtype)
        for a in range(self.n_agents):
            rows = idx == a
            if rows.any():
                out[rows] = self.actors[a](obs[rows])
        return self._apply_action_mask(out, agent_onehot)

    def save_per_agent(self, out_dir, agent_names):
        """Write one deployable file per intersection: actor_<tls_id>.pt.

        Each file holds only that intersection's weights, so a controller in
        the field loads its own model and nothing else. The filename says
        "actor" for both families because the deployed object is the same
        thing either way: observation -> argmax -> action."""
        os.makedirs(out_dir, exist_ok=True)
        paths = []
        for i, name in enumerate(agent_names):
            p = os.path.join(out_dir, f"actor_{name}.pt")
            torch.save(self.actors[i].state_dict(), p)
            paths.append(p)
        return paths


class IndependentActors(PerAgentMLPs, _PolicyBase):
    """One fully separate network per intersection - no shared weights at all.

    Each intersection gets its own brain, free to specialize to that junction's
    geometry (3-way vs 4-way, differing lane counts and demand), and at
    deployment each controller runs only its own model file. The cost is data:
    with N intersections, each network sees roughly 1/N of the experience a
    shared actor would, so this generally needs a larger step budget.

    No agent-id input is needed here - a dedicated network already knows who it
    is. agent_onehot is still accepted, used only to route each row to its own
    sub-network, so this stays a drop-in replacement for Actor.
    """

    def __init__(self, obs_dim, n_agents, act_dim=2, hidden_sizes=(128, 128)):
        super().__init__(obs_dim, n_agents, out_dim=act_dim, hidden_sizes=hidden_sizes)
        self.act_dim = act_dim


def make_actor(actor_mode, obs_dim, n_agents, act_dim=2, hidden_sizes=(128, 128)):
    """actor_mode: "shared" -> Actor, "independent" -> IndependentActors."""
    if actor_mode == "shared":
        return Actor(obs_dim, n_agents, act_dim=act_dim, hidden_sizes=hidden_sizes)
    if actor_mode == "independent":
        return IndependentActors(obs_dim, n_agents, act_dim=act_dim, hidden_sizes=hidden_sizes)
    raise ValueError(f"unknown actor_mode {actor_mode!r} (expected 'shared' or 'independent')")


def _infer_act_dim(state, mode):
    """Read the action-space size off the checkpoint's final layer.

    A cyclic actor ends in a 2-unit layer and a phase-selection actor in a
    4-unit one, and nothing else in the file says which. Inferring it means the
    evaluation and deployment scripts do not have to be told the action mode a
    checkpoint was trained in, and cannot silently build the wrong-sized model.
    """
    prefix = "actors.0." if mode == "independent" else "body."
    layers = [(int(k[len(prefix):].split(".")[0]), v.shape[0])
              for k, v in state.items()
              if k.startswith(prefix) and k.endswith(".weight") and v.ndim == 2]
    return max(layers)[1] if layers else None


def load_actor(path, obs_dim, n_agents, device=None, act_dim=None, hidden_sizes=(128, 128)):
    """Load a checkpoint written by either actor layout.

    The two layouts have incompatible parameter shapes (the shared actor takes
    obs_dim + n_agents inputs; each independent network takes obs_dim), so the
    layout is inferred from the checkpoint's own keys rather than requiring the
    caller to remember which flag produced it. IndependentActors stores its
    sub-networks under "actors.<i>."; Actor stores a single "body.".
    """
    state = torch.load(path, map_location=device or "cpu")
    mode = "independent" if any(k.startswith("actors.") for k in state) else "shared"
    if act_dim is None:
        act_dim = _infer_act_dim(state, mode) or 2
    actor = make_actor(mode, obs_dim, n_agents, act_dim=act_dim, hidden_sizes=hidden_sizes)
    actor.load_state_dict(state)
    if device is not None:
        actor = actor.to(device)
    actor.eval()
    return actor


class CentralizedCritic(nn.Module):
    def __init__(self, state_dim, n_agents, hidden_sizes=(128, 128)):
        super().__init__()
        in_dim = state_dim + n_agents
        self.body = _mlp(in_dim, hidden_sizes, 1)

    def forward(self, state, agent_onehot):
        x = torch.cat([state, agent_onehot], dim=-1)
        return self.body(x).squeeze(-1)  # shape (B,)


def agent_onehot_matrix(n_agents, device=None, dtype=torch.float32):
    """Identity matrix - row i is agent i's one-hot id."""
    return torch.eye(n_agents, device=device, dtype=dtype)
