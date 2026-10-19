"""
MA2C (Chu, Wang, Codeca, Li, "Multi-Agent Deep Reinforcement Learning for
Large-Scale Traffic Signal Control", IEEE T-ITS 2020), ported from the
authors' TensorFlow code (github.com/cts198859/deeprl_signal_control,
agents/policies.py FPLstmACPolicy, agents/utils.py fc/lstm/ortho_init,
config/config_ma2c_real.ini) to PyTorch, layer for layer:

  - one policy per intersection, nothing shared;
  - per policy, the actor and the critic are two SEPARATE networks of the same
    shape: fc(state -> 128, relu) and fc(fingerprint -> 64, relu), concatenated,
    then an LSTM with 64 units, then softmax (actor) or linear (critic);
  - every weight orthogonally initialised with scale sqrt(2), biases 0;
  - the LSTM is the authors' own cell (gate order i, f, o, u), whose state is
    zeroed by the PRE-step done flag, so it forgets at an episode start;
  - RMSprop with TF1 semantics (squared-gradient average starts at 1, epsilon
    inside the square root), global-norm gradient clipping per policy
    (tf.clip_by_global_norm: scale by clip / max(norm, clip)).

The 20 networks (10 junctions x actor/critic) are stored stacked - every
weight has a leading (n_agents, 2) axis - and run with one batched matmul per
layer instead of 20 small ones. Nothing is shared: slice [i, k] is junction
i's actor (k = 0) or critic (k = 1) and receives gradient only from it. This
was checked equal (to 6e-8) against a one-network-at-a-time implementation.

The one thing added is the action mask (junctions here have 3 or 4 green
phases, the action space is 4): masked logits before the softmax, exactly as
in the MAPPO/QMIX models, so a 3-phase junction can never pick phase 4.
"""
import math

import numpy as np
import torch
import torch.nn as nn

from mappo_model import MASKED_LOGIT

N_FC_WAVE = 128   # num_fw
N_FC_FP = 64      # num_fp
N_LSTM = 64       # num_lstm


def _ortho(shape, scale=math.sqrt(2.0)):
    """agents/utils.py ortho_init for a TF weight of shape (in, out)."""
    a = np.random.standard_normal(shape)
    u, _, v = np.linalg.svd(a, full_matrices=False)
    q = u if u.shape == shape else v
    return scale * q


def _stacked(n_agents, n_in, n_out):
    """(n_agents, 2, n_in, n_out) weights, each slice its own orthogonal init."""
    w = np.stack([np.stack([_ortho((n_in, n_out)) for _ in range(2)]) for _ in range(n_agents)])
    return nn.Parameter(torch.as_tensor(w, dtype=torch.float32))


class MA2CAgents(nn.Module):
    """State tensors are (n_agents, B, 2, 2*N_LSTM): index 0 of the third axis
    is the actor LSTM, 1 the critic LSTM, as in the authors' `states`
    placeholder; the last axis is [c, h]."""

    def __init__(self, n_agents, n_s, n_f, n_a):
        super().__init__()
        self.n_agents, self.n_s, self.n_f, self.n_a = n_agents, n_s, n_f, n_a
        self.obs_dim = n_s + n_f
        N = n_agents
        self.fcw_w, self.fcw_b = _stacked(N, n_s, N_FC_WAVE), nn.Parameter(torch.zeros(N, 2, N_FC_WAVE))
        self.fcf_w, self.fcf_b = _stacked(N, n_f, N_FC_FP), nn.Parameter(torch.zeros(N, 2, N_FC_FP))
        self.lstm_wx = _stacked(N, N_FC_WAVE + N_FC_FP, 4 * N_LSTM)
        self.lstm_wh = _stacked(N, N_LSTM, 4 * N_LSTM)
        self.lstm_b = nn.Parameter(torch.zeros(N, 2, 4 * N_LSTM))
        self.pi_w = nn.Parameter(torch.as_tensor(np.stack([_ortho((N_LSTM, n_a)) for _ in range(N)]),
                                                 dtype=torch.float32))
        self.pi_b = nn.Parameter(torch.zeros(N, n_a))
        self.v_w = nn.Parameter(torch.as_tensor(np.stack([_ortho((N_LSTM, 1)) for _ in range(N)]),
                                                dtype=torch.float32))
        self.v_b = nn.Parameter(torch.zeros(N, 1))
        self.register_buffer("action_mask", torch.ones(N, n_a, dtype=torch.bool), persistent=False)

    def set_action_mask(self, mask):
        self.action_mask = torch.as_tensor(mask, dtype=torch.bool, device=self.action_mask.device)

    def init_state(self, batch):
        return torch.zeros(self.n_agents, batch, 2, 2 * N_LSTM, device=self.action_mask.device)

    def run(self, obs, dones, state):
        """obs (T, N, B, obs_dim), dones (T, B) pre-step, state (N, B, 2, 2*N_LSTM).
        Returns probs (T, N, B, n_a), values (T, N, B), final state."""
        T, N, B, _ = obs.shape
        x = obs.unsqueeze(2)                                           # (T, N, 1, B, d) -> both heads
        hw = torch.relu(x[..., :self.n_s] @ self.fcw_w + self.fcw_b.unsqueeze(-2))
        hf = torch.relu(x[..., self.n_s:] @ self.fcf_w + self.fcf_b.unsqueeze(-2))
        zx = torch.cat([hw, hf], dim=-1) @ self.lstm_wx + self.lstm_b.unsqueeze(-2)   # (T, N, 2, B, 4H)
        st = state.transpose(1, 2)                                     # (N, 2, B, 2H)
        c, h = st[..., :N_LSTM], st[..., N_LSTM:]
        hs = []
        for t in range(T):
            keep = (1.0 - dones[t]).view(1, 1, B, 1)
            c, h = c * keep, h * keep
            i, f, o, u = (zx[t] + h @ self.lstm_wh).chunk(4, dim=-1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(u)
            h = torch.sigmoid(o) * torch.tanh(c)
            hs.append(h)
        hs = torch.stack(hs)                                           # (T, N, 2, B, H)
        logits = hs[:, :, 0] @ self.pi_w + self.pi_b.unsqueeze(-2)     # (T, N, B, n_a)
        logits = logits.masked_fill(~self.action_mask.unsqueeze(1), MASKED_LOGIT)
        v = (hs[:, :, 1] @ self.v_w + self.v_b.unsqueeze(-2)).squeeze(-1)
        return torch.softmax(logits, dim=-1), v, torch.cat([c, h], dim=-1).transpose(1, 2)

    @torch.no_grad()
    def step(self, obs, dones, state):
        """One forward step for every agent. obs (N, B, obs_dim), dones (B,)."""
        p, v, s = self.run(obs.unsqueeze(0), dones.unsqueeze(0), state)
        return p[0], v[0], s

    def clip_grad_per_agent(self, max_norm):
        """tf.clip_by_global_norm over each junction's own actor+critic weights."""
        params = [p for p in self.parameters() if p.grad is not None]
        sq = sum(p.grad.pow(2).reshape(self.n_agents, -1).sum(1) for p in params)
        norm = sq.sqrt()
        scale = max_norm / torch.clamp(norm, min=max_norm)             # 1 where norm <= max_norm
        for p in params:
            p.grad.mul_(scale.view(-1, *([1] * (p.grad.dim() - 1))))
        return norm


class TF1RMSprop(torch.optim.Optimizer):
    """tf.train.RMSPropOptimizer(lr, decay, epsilon), momentum 0, centered False:
    ms starts at ONE, ms = decay*ms + (1-decay)*g^2, var -= lr*g/sqrt(ms+eps).
    torch.optim.RMSprop starts ms at 0 and adds eps outside the root, which
    makes the first updates far larger - not the authors' optimizer."""

    def __init__(self, params, lr, alpha=0.99, eps=1e-5):
        super().__init__(params, dict(lr=lr, alpha=alpha, eps=eps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "ms" not in st:
                    st["ms"] = torch.ones_like(p)
                ms = st["ms"]
                ms.mul_(g["alpha"]).addcmul_(p.grad, p.grad, value=1 - g["alpha"])
                p.addcdiv_(p.grad, (ms + g["eps"]).sqrt(), value=-g["lr"])


class FingerprintObs:
    """Builds MA2C's state from the env's 13-float observation, outside the env:
    neighbour features multiplied by coop_gamma (envs/env.py _get_state), then
    each neighbour's previous policy minus its last entry (update_fingerprint),
    zero-padded where a junction has fewer neighbours than slots. The neighbour
    slots of the 13-float observation follow env.tls_neighbors (sorted), and so
    do the fingerprint slots."""

    def __init__(self, env, coop_gamma):
        self.agents = list(env.possible_agents)
        self.n_a = env.action_spaces[self.agents[0]].n
        self.nb_start = env.max_own_lanes + 2
        self.max_nb = env.max_neighbors
        self.coop_gamma = coop_gamma
        idx = {a: k for k, a in enumerate(self.agents)}
        self.nb_idx = [[idx[n] for n in env.tls_neighbors[a]] for a in self.agents]
        self.n_s = env.max_obs_dim
        self.n_f = self.max_nb * (self.n_a - 1)
        mask = np.asarray(env.action_mask_matrix(), dtype=np.float64)
        self.uniform = mask / mask.sum(axis=1, keepdims=True)   # envs/env.py _init_policy

    def build(self, obs_arr, policy):
        """obs_arr (n_agents, 13) and policy (n_agents, n_a) from the previous
        step -> (n_agents, n_s + n_f) float32."""
        out = np.zeros((len(self.agents), self.n_s + self.n_f), dtype=np.float32)
        out[:, :self.n_s] = obs_arr
        out[:, self.nb_start:self.n_s] *= self.coop_gamma
        for i, nbs in enumerate(self.nb_idx):
            for k, j in enumerate(nbs):
                o = self.n_s + k * (self.n_a - 1)
                out[i, o:o + self.n_a - 1] = policy[j, :-1]
        return out

    def spatial_reward(self, r):
        """envs/env.py step(), real_net branch, ma2c: own reward plus coop_gamma
        times each neighbour's, divided by the number of junctions summed."""
        return np.array([(r[i] + self.coop_gamma * sum(r[j] for j in nbs)) / (1 + len(nbs))
                         for i, nbs in enumerate(self.nb_idx)], dtype=np.float32)


def load_ma2c(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    m = MA2CAgents(ck["n_agents"], ck["n_s"], ck["n_f"], ck["n_a"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device), ck


def save_ma2c(model, path, **meta):
    # plain Python numbers only: torch.load(weights_only=True) refuses numpy scalars
    meta = {k: (v.item() if hasattr(v, "item") else v) for k, v in meta.items()}
    torch.save(dict(state_dict=model.state_dict(), n_agents=int(model.n_agents), n_s=int(model.n_s),
                    n_f=int(model.n_f), n_a=int(model.n_a), **meta), path)
