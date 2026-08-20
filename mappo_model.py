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


class Actor(nn.Module):
    def __init__(self, obs_dim, n_agents, act_dim=2, hidden_sizes=(128, 128), use_agent_id=True):
        super().__init__()
        self.use_agent_id = use_agent_id
        in_dim = obs_dim + (n_agents if use_agent_id else 0)
        self.body = _mlp(in_dim, hidden_sizes, act_dim)

    def forward(self, obs, agent_onehot=None):
        x = torch.cat([obs, agent_onehot], dim=-1) if self.use_agent_id else obs
        return self.body(x)  # logits, shape (B, act_dim)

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
