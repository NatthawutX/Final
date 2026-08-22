"""
Value-decomposition networks for the SUMO multi-agent traffic signal env:
VDN (Sunehag et al. 2018) and QMIX (Rashid et al. 2018).

This is the third MARL family in the comparison, and it differs from the other
two in *where* the coordination lives:

  independent learners (train_sb3.py)   no coordination mechanism at all;
                                        each intersection optimises its own
                                        return and the others are just noise
  policy-gradient CTDE (train_mappo.py) a centralized critic supplies a better
                                        baseline, but each agent still gets its
                                        own reward signal
  value decomposition (here)            ONE team reward for the whole network,
                                        split back into per-agent credit by the
                                        mixer's learned structure

That last row is the point. Our measurements say a flat team reward is the
worst thing you can do to MAPPO (-1052.7 vs -777.9 for local reward), because
every intersection is rewarded for luck happening elsewhere. VDN and QMIX are
the standard answer to exactly that failure: rather than handing the team
reward to each agent, they learn a joint action-value Q_tot that FACTORS into
per-agent Q_i, so the gradient reaching agent i is scaled by how much agent i
actually moved Q_tot. So this is a fair test of whether structured credit
assignment rescues the team reward, not a repeat of the same experiment.

Both mixers obey the monotonicity constraint

    d Q_tot / d Q_i  >=  0    for all i

which is what makes decentralized execution valid: if raising your own Q_i can
never lower the team's Q_tot, then every agent greedily taking argmax_a Q_i(o,a)
reproduces the argmax of Q_tot. VDN enforces it structurally (a plain sum);
QMIX enforces it by generating strictly non-negative mixing weights.

At deployment BOTH collapse to the same thing as MAPPO-independent: intersection
i loads its own Q_i and takes argmax. The mixer, like MAPPO's centralized
critic, exists only during training and is thrown away - which is why
save_per_agent() writes files in the same actor_<tls_id>.pt form.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from mappo_model import PerAgentMLPs, _mlp


class AgentQNetworks(PerAgentMLPs):
    """One separate Q-network per intersection: Q_i(o_i, .) -> (B, n_actions).

    Deliberately the independent (not parameter-shared) layout, for the same
    reason MAPPO-independent won: each junction has its own geometry, and the
    thesis' requirement is one brain per intersection that can be deployed on
    its own.

    Inherits routing and per-intersection export from PerAgentMLPs; the only
    difference from IndependentActors is semantic - these outputs are action
    VALUES, not logits, so there is no Categorical distribution over them.
    Greedy action = argmax, which is exactly what a softmax-free deployment
    controller already does.
    """

    def __init__(self, obs_dim, n_agents, n_actions=2, hidden_sizes=(128, 128)):
        super().__init__(obs_dim, n_agents, out_dim=n_actions, hidden_sizes=hidden_sizes)
        self.n_actions = n_actions

    def greedy(self, obs, agent_onehot):
        """Per-agent greedy action - what a field controller computes."""
        return self.forward(obs, agent_onehot).argmax(dim=-1)


class VDNMixer(nn.Module):
    """Q_tot = sum_i Q_i.

    No parameters and no access to the global state. Monotonicity is exact and
    structural (d Q_tot / d Q_i = 1), so this is the most conservative possible
    factorization: it can only represent team values that are additive in the
    agents. That is an assumption about the traffic network, and a testable
    one - if VDN underperforms QMIX here, the reason is that congestion at one
    junction changes what a *different* junction's action is worth, which plain
    addition cannot express.
    """

    def __init__(self, n_agents, state_dim=None):
        super().__init__()
        self.n_agents = n_agents

    def forward(self, agent_qs, state=None):
        # agent_qs: (B, n_agents) - the chosen action's Q per agent
        return agent_qs.sum(dim=1)


class QMixMixer(nn.Module):
    """Q_tot = f(Q_1..Q_n ; state), with f monotone non-decreasing in every Q_i.

    A two-layer mixing network whose weights are *generated* from the global
    state by hypernetworks, then passed through abs() so they are non-negative
    - that abs is the entire monotonicity guarantee. Biases are unconstrained
    (a bias cannot flip the sign of a partial derivative), and the final bias
    comes from a small state-conditioned network so Q_tot can absorb a
    state-dependent offset that has nothing to do with any agent's action -
    here, mostly which of the three time-of-day scenarios is running, which the
    state's scenario one-hot exposes directly.

    Strictly more expressive than VDN: the mixing weights change with traffic
    conditions, so the same local Q_i can count for more when the state says
    that junction is the network's bottleneck. The cost is that it needs the
    global state, i.e. it is centralized-training-only, which is fine here for
    exactly the reason MAPPO's critic is.
    """

    def __init__(self, n_agents, state_dim, embed_dim=32, hyper_hidden=64):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim

        # weights: state -> (n_agents x embed_dim) and (embed_dim x 1)
        self.hyper_w1 = _mlp(state_dim, (hyper_hidden,), n_agents * embed_dim, activation=nn.ReLU)
        self.hyper_w2 = _mlp(state_dim, (hyper_hidden,), embed_dim, activation=nn.ReLU)
        # biases: unconstrained
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = _mlp(state_dim, (embed_dim,), 1, activation=nn.ReLU)

    def forward(self, agent_qs, state):
        # agent_qs: (B, n_agents), state: (B, state_dim)
        B = agent_qs.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(B, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs.view(B, 1, self.n_agents), w1) + b1)

        w2 = torch.abs(self.hyper_w2(state)).view(B, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)
        return (torch.bmm(hidden, w2) + b2).view(B)


def make_mixer(kind, n_agents, state_dim, embed_dim=32):
    if kind == "vdn":
        return VDNMixer(n_agents, state_dim)
    if kind == "qmix":
        return QMixMixer(n_agents, state_dim, embed_dim=embed_dim)
    raise ValueError(f"unknown mixer {kind!r} (expected 'vdn' or 'qmix')")
