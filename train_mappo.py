"""
Custom MAPPO (CTDE) trainer for the SUMO multi-agent traffic signal env.

Why this exists instead of reusing train_sb3.py: train_sb3.py trains IPPO
with parameter sharing - each intersection's actor AND critic only ever see
that intersection's own local observation (padded/concatenated by SuperSuit,
but never combined into a true global state). There is no mechanism for one
intersection's critic to be informed by what's happening elsewhere on the
network. This script adds a centralized critic (sees sumo_env's state(),
i.e. the whole network) while keeping the actor fully decentralized (each
agent only ever conditions on its own local observation, exactly like IPPO) -
this is the standard CTDE MAPPO setup, and lets us do a clean ablation:
same actor architecture, only the critic's visibility differs.

Usage:
    python train_mappo.py --timesteps 500000
    python train_mappo.py --timesteps 500000 --num-envs 4
    python train_mappo.py --timesteps 500000 --reward-mode team   # for a later QMIX-style comparison
    python train_mappo.py --resume --timesteps 250000             # continue from mappo_final.pt
"""
import argparse
import os
import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from sumo_env import env_creator, REWARD_PROFILES
from mappo_model import (Actor, IndependentActors, CentralizedCritic,
                         agent_onehot_matrix, make_actor)


class RunningMeanStd:
    """Welford's online algorithm for a running mean/variance, used for
    reward scaling below. Same approach as Gymnasium's NormalizeReward /
    SB3's VecNormalize(norm_reward=True)."""
    def __init__(self, epsilon=1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x):
        batch_mean = float(np.mean(x))
        batch_var = float(np.var(x))
        batch_count = np.size(x)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count


class RewardScaler:
    """Divides rewards by the running std of the discounted return (NOT
    subtracting the mean - that would change the MDP's optimal policy).
    Motivation: this env's reward includes a teleport penalty term
    (50 * teleport count) that can spike returns by orders of magnitude
    relative to a normal step, which was observed to make the critic's
    value loss swing from ~1e2 to >1e6 between updates and destabilize
    training. Tracks one running statistic shared across all env/agent
    reward streams (they're homogeneous - same reward formula per agent)."""
    def __init__(self, num_envs, n_agents, gamma, epsilon=1e-8):
        self.gamma = gamma
        self.epsilon = epsilon
        self.rms = RunningMeanStd()
        self.discounted_return = np.zeros((num_envs, n_agents), dtype=np.float64)

    def scale(self, rewards, dones):
        # dones: shape (num_envs,) - broadcasts over the agent axis
        self.discounted_return = self.discounted_return * self.gamma + rewards
        self.rms.update(self.discounted_return)
        scaled = rewards / np.sqrt(self.rms.var + self.epsilon)
        self.discounted_return[dones.astype(bool)] = 0.0
        return scaled


def dict_to_array(obs_dict, agents):
    return np.stack([obs_dict[a] for a in agents], axis=0)  # (n_agents, obs_dim)


def vec_reset(envs, executor, route_idx=None):
    if route_idx is None:
        results = list(executor.map(lambda e: e.reset(), envs))
    else:
        results = list(executor.map(lambda e: e.reset(options={"route_idx": route_idx}), envs))
    return results  # list of (obs_dict, info_dict)


def vec_step(envs, actions_per_env, executor):
    return list(executor.map(lambda p: p[0].step(p[1]), zip(envs, actions_per_env)))


def make_envs(num_envs, net_file, route_file, sim_max_time, reward_mode, reward_alpha, base_seed, use_gui=False,
              reward_profile="v1", reward_w_stops=None, action_mode="cyclic"):
    envs = []
    for i in range(num_envs):
        envs.append(env_creator({
            "net_file": net_file,
            "route_file": route_file,
            "sim_max_time": sim_max_time,
            "reward_mode": reward_mode,
            "reward_alpha": reward_alpha,
            "reward_profile": reward_profile,
            "reward_w_stops": reward_w_stops,
            "action_mode": action_mode,
            "seed": base_seed + i,
            "use_gui": use_gui and i == 0,  # only show GUI for the first instance if requested
        }))
    return envs


def compute_gae(rewards, values, dones, last_values, gamma, gae_lambda):
    """rewards, values: (T, n_agents). dones, last_values: (n_agents,) broadcastable
    per-timestep done (T,). Returns advantages, returns of shape (T, n_agents)."""
    T, n_agents = rewards.shape
    advantages = np.zeros((T, n_agents), dtype=np.float32)
    last_gae = np.zeros(n_agents, dtype=np.float32)
    for t in reversed(range(T)):
        mask = 1.0 - dones[t]
        next_value = last_values if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * mask - values[t]
        last_gae = delta + gamma * gae_lambda * mask * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500000,
                         help="Total decision-steps across all envs/agents (rollout_steps * num_envs * iterations)")
    parser.add_argument("--num-envs", type=int, default=4, help="Parallel SUMO instances (Phase 0.5 traci labels)")
    parser.add_argument("--rollout-steps", type=int, default=128, help="Decision steps collected per env per PPO update")
    parser.add_argument("--epochs", type=int, default=4,
                        help="PPO epochs per update. Was 10, which measurably damaged "
                             "training here: in a controlled run (independent actors, same "
                             "40k steps and seed, only this flag differing) epochs=10 peaked "
                             "at update 30 and then degraded, ending 83 worse than it started, "
                             "while epochs=4 improved by 262 and was still improving at the "
                             "end - best eval -1218.7 vs -1329.9. Reusing each rollout ten "
                             "times pushes the policy further from the data that produced it "
                             "than PPO clipping can contain.")
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--actor-mode", type=str, default="shared",
                        choices=["shared", "independent"],
                        help="shared: one parameter-shared actor for all intersections "
                             "(told who it is via an agent-id one-hot). independent: a "
                             "separate network per intersection - each junction gets its "
                             "own brain and its own deployable file, at the cost of each "
                             "network seeing ~1/N of the experience.")
    parser.add_argument("--reward-mode", type=str, default="local", choices=["local", "team", "mixed"])
    parser.add_argument("--reward-alpha", type=float, default=0.5)
    parser.add_argument("--action-mode", type=str, default="cyclic",
                        choices=["cyclic", "phase"],
                        help="cyclic: Discrete(2), extend or advance to the next green. "
                             "phase: Discrete(max green phases), the action IS the phase "
                             "to show, so an empty approach can be skipped. Unlike "
                             "--reward-profile this changes the network's output size, so "
                             "a checkpoint only loads in the mode it was trained in.")
    parser.add_argument("--reward-profile", type=str, default="v1",
                        choices=sorted(REWARD_PROFILES),
                        help="Reward weight set for TRAINING. v1 is what every model up to "
                             "2026-09-21 used; v2 recalibrates for the cars-only demand and "
                             "adds the stop term. Evaluation always uses v1 - see below.")
    parser.add_argument("--reward-w-stops", type=float, default=None,
                        help="Override just the stop weight, e.g. --reward-profile v1 "
                             "--reward-w-stops 0.0769 to add stops without rebalancing")
    parser.add_argument("--run-name", type=str, default=None,
                         help="Overrides the models_mappo/logs_mappo subdirectory name "
                              "(default: MAPPO, or MAPPO_<reward-mode> if not local). "
                              "Use this for test runs / hyperparameter sweeps so they never "
                              "collide with - or overwrite - your main run's checkpoints.")
    parser.add_argument("--eval-every", type=int, default=10, help="Run an eval episode every N updates")
    parser.add_argument("--patience", type=int, default=8, help="Stop after this many evals with no improvement")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--route-file", type=str,
                        default="routes_morning.rou.xml,routes_midday.rou.xml,"
                                "routes_evening.rou.xml",
                        help="Comma-separated scenario route files. Overriding this "
                             "is how to train against an alternative demand level "
                             "without overwriting the committed route files - "
                             "swapping those in place leaves the wrong demand on "
                             "disk if the run dies partway.")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    net_file = "map.net.xml"
    route_file = args.route_file
    sim_max_time = 3600

    if args.run_name:
        algo_dir = args.run_name
    else:
        algo_dir = "MAPPO" if args.reward_mode == "local" else f"MAPPO_{args.reward_mode}"
    models_dir = os.path.join("models_mappo", algo_dir)
    log_dir = os.path.join("logs_mappo", algo_dir)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    # A resumed run must not clobber the previous run's log: together they are
    # the learning curve, and the first segment is unrecoverable once
    # overwritten. Each segment gets its own numbered file instead.
    log_path = os.path.join(log_dir, "train_log.csv")
    if args.resume and os.path.exists(log_path):
        n = 2
        while os.path.exists(os.path.join(log_dir, f"train_log_{n}.csv")):
            n += 1
        log_path = os.path.join(log_dir, f"train_log_{n}.csv")

    print(f"\n>> Starting Training: MAPPO (CTDE - centralized critic, decentralized actor)")
    print(f"Action mode: {args.action_mode}")
    print(f"Reward profile: {args.reward_profile}"
          + (f" (stop weight overridden to {args.reward_w_stops})" if args.reward_w_stops is not None else "")
          + "  [eval always scored on v1]")
    print(f"Reward mode: {args.reward_mode}" + (f" (alpha={args.reward_alpha})" if args.reward_mode == "mixed" else ""))
    print(f"Parallel SUMO instances: {args.num_envs}, rollout_steps={args.rollout_steps}\n")

    envs = make_envs(args.num_envs, net_file, route_file, sim_max_time,
                      args.reward_mode, args.reward_alpha, base_seed=args.seed, use_gui=args.gui,
                      reward_profile=args.reward_profile, reward_w_stops=args.reward_w_stops,
                      action_mode=args.action_mode)
    eval_env = env_creator({
        "net_file": net_file, "route_file": route_file, "sim_max_time": sim_max_time,
        # The action space, unlike the reward weights, MUST match training -
        # the actor's output layer is sized to it.
        "action_mode": args.action_mode,
        "reward_mode": "local",  # always score eval on the raw local reward, regardless of training reward_mode,
                                  # so runs with different --reward-mode remain comparable on the same yardstick
        # Same argument for the weights: eval stays on profile v1 (the default)
        # whatever the run trains on, so best_eval and the checkpoint it selects
        # mean the same thing across every run in the sweep. A v2-trained run
        # scored on v2 would be reporting a different quantity.
        "seed": args.seed + 9999,
    })

    agents = envs[0].possible_agents
    n_agents = len(agents)
    obs_dim = envs[0].max_obs_dim
    state_dim = envs[0].state_space.shape[0]

    device = torch.device(args.device)
    act_dim = envs[0].action_spaces[agents[0]].n
    actor = make_actor(args.actor_mode, obs_dim, n_agents, act_dim=act_dim).to(device)
    # 3-phase junctions cannot use the 4th action; mask it so it is never
    # sampled and never enters a log-prob or the entropy term.
    actor.set_action_mask(envs[0].action_mask_matrix())
    critic = CentralizedCritic(state_dim, n_agents).to(device)
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)

    final_actor_path = os.path.join(models_dir, "mappo_actor_final.pt")
    final_critic_path = os.path.join(models_dir, "mappo_critic_final.pt")
    best_actor_path = os.path.join(models_dir, "best_actor.pt")
    best_critic_path = os.path.join(models_dir, "best_critic.pt")
    best_score_path = os.path.join(models_dir, "best_eval.txt")

    if args.resume and os.path.exists(final_actor_path):
        print(f">> Resuming from {final_actor_path}")
        actor.load_state_dict(torch.load(final_actor_path, map_location=device))
        if os.path.exists(final_critic_path):
            critic.load_state_dict(torch.load(final_critic_path, map_location=device))

    agent_ids = agent_onehot_matrix(n_agents, device=device)          # (n_agents, n_agents)
    agent_ids_all_envs = agent_ids.repeat(args.num_envs, 1)           # (num_envs*n_agents, n_agents)

    executor = ThreadPoolExecutor(max_workers=args.num_envs)

    reset_results = vec_reset(envs, executor)
    obs_current = [dict_to_array(o, agents) for o, _ in reset_results]     # list[num_envs] of (n_agents, obs_dim)
    state_current = [env.state() for env in envs]                          # list[num_envs] of (state_dim,)
    reward_scaler = RewardScaler(args.num_envs, n_agents, args.gamma)

    updates_per_run = max(1, args.timesteps // (args.rollout_steps * args.num_envs))
    best_eval_score = -float("inf")
    # Carry the previous run's best across a --resume. Without this, the first
    # eval of a resumed run overwrites best_actor.pt however much worse it is,
    # silently downgrading the checkpoint every evaluation script reads - and
    # the resumed weights come from the FINAL checkpoint, which by definition
    # is not the best one.
    if args.resume and os.path.exists(best_score_path):
        with open(best_score_path) as f:
            best_eval_score = float(f.read().strip())
        print(f">> Carrying forward previous best eval: {best_eval_score:.1f}")
    no_improve = 0
    global_step = 0
    log_rows = []

    print(f"Planned PPO updates: {updates_per_run} "
          f"(~{updates_per_run * args.rollout_steps * args.num_envs} decision-steps)\n")

    # Accumulates each env's reward since its LAST true episode boundary (not
    # since the last PPO update - an episode is ~240 decision-steps and spans
    # multiple rollout_steps=128 windows). Must live outside the update loop:
    # resetting it every update would truncate this to "reward since the last
    # update started," which drifts against the (fixed) episode length and
    # produces a fake sawtooth pattern in the logged mean_ep_return instead of
    # the true full-episode return. Only actually zeroed per-env on that env's
    # done_i, inside the loop below. Does NOT affect buf_rewards/GAE/PPO - those
    # are written from the raw per-step reward every timestep regardless.
    running_ep_return = np.zeros(args.num_envs, dtype=np.float32)

    try:
        for update in range(1, updates_per_run + 1):
            buf_obs = np.zeros((args.rollout_steps, args.num_envs, n_agents, obs_dim), dtype=np.float32)
            buf_state = np.zeros((args.rollout_steps, args.num_envs, state_dim), dtype=np.float32)
            buf_actions = np.zeros((args.rollout_steps, args.num_envs, n_agents), dtype=np.int64)
            buf_logprobs = np.zeros((args.rollout_steps, args.num_envs, n_agents), dtype=np.float32)
            buf_values = np.zeros((args.rollout_steps, args.num_envs, n_agents), dtype=np.float32)
            buf_rewards = np.zeros((args.rollout_steps, args.num_envs, n_agents), dtype=np.float32)
            buf_dones = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)

            episode_returns = []  # for logging: mean-per-agent-reward summed per finished episode

            for t in range(args.rollout_steps):
                obs_batch_np = np.concatenate(obs_current, axis=0)  # (num_envs*n_agents, obs_dim)
                state_batch_np = np.concatenate(
                    [np.repeat(s[None, :], n_agents, axis=0) for s in state_current], axis=0
                )  # (num_envs*n_agents, state_dim)

                obs_t = torch.as_tensor(obs_batch_np, dtype=torch.float32, device=device)
                state_t = torch.as_tensor(state_batch_np, dtype=torch.float32, device=device)

                with torch.no_grad():
                    actions_t, logprobs_t = actor.act(obs_t, agent_ids_all_envs)
                    values_t = critic(state_t, agent_ids_all_envs)

                actions_np = actions_t.cpu().numpy().reshape(args.num_envs, n_agents)
                logprobs_np = logprobs_t.cpu().numpy().reshape(args.num_envs, n_agents)
                values_np = values_t.cpu().numpy().reshape(args.num_envs, n_agents)

                actions_per_env = [
                    {agents[j]: int(actions_np[i, j]) for j in range(n_agents)}
                    for i in range(args.num_envs)
                ]
                step_results = vec_step(envs, actions_per_env, executor)

                raw_rewards = np.zeros((args.num_envs, n_agents), dtype=np.float32)
                dones = np.zeros(args.num_envs, dtype=np.float32)
                for i, (obs_i, rewards_i, terms_i, truncs_i, infos_i) in enumerate(step_results):
                    raw_rewards[i] = [rewards_i[a] for a in agents]
                    dones[i] = float(all(terms_i.values()) if terms_i else True)
                scaled_rewards = reward_scaler.scale(raw_rewards, dones)

                next_obs_current = [None] * args.num_envs
                next_state_current = [None] * args.num_envs

                for i, (obs_i, rewards_i, terms_i, truncs_i, infos_i) in enumerate(step_results):
                    reward_row = raw_rewards[i]
                    done_i = bool(dones[i])

                    buf_obs[t, i] = obs_current[i]
                    buf_state[t, i] = state_current[i]
                    buf_actions[t, i] = actions_np[i]
                    buf_logprobs[t, i] = logprobs_np[i]
                    buf_values[t, i] = values_np[i]
                    buf_rewards[t, i] = scaled_rewards[i]  # PPO trains on the scaled reward
                    buf_dones[t, i] = float(done_i)

                    running_ep_return[i] += float(reward_row.mean())  # logging uses the RAW reward - interpretable

                    if done_i:
                        episode_returns.append(running_ep_return[i])
                        running_ep_return[i] = 0.0
                        reset_obs, _ = envs[i].reset()
                        next_obs_current[i] = dict_to_array(reset_obs, agents)
                        next_state_current[i] = envs[i].state()
                    else:
                        next_obs_current[i] = dict_to_array(obs_i, agents)
                        next_state_current[i] = envs[i].state()

                obs_current = next_obs_current
                state_current = next_state_current
                global_step += args.num_envs

            # Bootstrap value for whatever state we ended the rollout on
            with torch.no_grad():
                final_state_t = torch.as_tensor(
                    np.concatenate([np.repeat(s[None, :], n_agents, axis=0) for s in state_current], axis=0),
                    dtype=torch.float32, device=device,
                )
                final_values_np = critic(final_state_t, agent_ids_all_envs) \
                    .cpu().numpy().reshape(args.num_envs, n_agents)

            adv_all = np.zeros_like(buf_rewards)
            ret_all = np.zeros_like(buf_rewards)
            for i in range(args.num_envs):
                adv_i, ret_i = compute_gae(
                    buf_rewards[:, i, :], buf_values[:, i, :], buf_dones[:, i],
                    final_values_np[i], args.gamma, args.gae_lambda,
                )
                adv_all[:, i, :] = adv_i
                ret_all[:, i, :] = ret_i

            # Flatten (T, num_envs, n_agents) -> (T*num_envs*n_agents, ...) for PPO minibatch updates
            b_obs = buf_obs.reshape(-1, obs_dim)
            b_state = np.repeat(buf_state, n_agents, axis=1).reshape(-1, state_dim)
            b_agent_idx = np.tile(np.arange(n_agents), args.rollout_steps * args.num_envs)
            b_actions = buf_actions.reshape(-1)
            b_old_logprobs = buf_logprobs.reshape(-1)
            b_advantages = adv_all.reshape(-1)
            b_returns = ret_all.reshape(-1)

            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

            n_samples = b_obs.shape[0]
            obs_t_full = torch.as_tensor(b_obs, dtype=torch.float32, device=device)
            state_t_full = torch.as_tensor(b_state, dtype=torch.float32, device=device)
            agent_onehot_full = agent_ids[torch.as_tensor(b_agent_idx, dtype=torch.long, device=device)]
            actions_t_full = torch.as_tensor(b_actions, dtype=torch.long, device=device)
            old_logprobs_t_full = torch.as_tensor(b_old_logprobs, dtype=torch.float32, device=device)
            advantages_t_full = torch.as_tensor(b_advantages, dtype=torch.float32, device=device)
            returns_t_full = torch.as_tensor(b_returns, dtype=torch.float32, device=device)

            pg_losses, vf_losses, ent_losses = [], [], []
            for _ in range(args.epochs):
                perm = torch.randperm(n_samples, device=device)
                for start in range(0, n_samples, args.minibatch_size):
                    idx = perm[start:start + args.minibatch_size]

                    dist = actor.distribution(obs_t_full[idx], agent_onehot_full[idx])
                    new_logprobs = dist.log_prob(actions_t_full[idx])
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logprobs - old_logprobs_t_full[idx])
                    adv_b = advantages_t_full[idx]
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_range, 1.0 + args.clip_range) * adv_b
                    pg_loss = -torch.min(surr1, surr2).mean()

                    values_pred = critic(state_t_full[idx], agent_onehot_full[idx])
                    vf_loss = nn.functional.mse_loss(values_pred, returns_t_full[idx])

                    loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * entropy

                    optimizer.zero_grad()
                    loss.backward()
                    # Clip actor and critic gradients SEPARATELY. The reward's
                    # teleport-penalty term can spike hard (50 * teleport count),
                    # which can blow up vf_loss/its gradient by orders of
                    # magnitude relative to pg_loss. A single joint clip_grad_norm_
                    # over both networks' parameters computes one global norm - if
                    # the critic's gradient dominates it, the same shrink factor is
                    # applied to the actor's much smaller gradient too, silently
                    # stalling policy learning whenever the critic is having a bad
                    # batch. Actor and critic share no parameters, so there is no
                    # correctness reason to clip them jointly.
                    nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
                    nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(pg_loss.item())
                    vf_losses.append(vf_loss.item())
                    ent_losses.append(entropy.item())

            mean_ep_return = float(np.mean(episode_returns)) if episode_returns else float("nan")
            print(f"Update {update}/{updates_per_run} | step {global_step} | "
                  f"episodes finished: {len(episode_returns)} | mean ep return: {mean_ep_return:.3f} | "
                  f"pg_loss {np.mean(pg_losses):.4f} | vf_loss {np.mean(vf_losses):.4f} | entropy {np.mean(ent_losses):.4f}")

            log_rows.append({
                "update": update, "global_step": global_step,
                "mean_ep_return": mean_ep_return, "episodes": len(episode_returns),
                "pg_loss": float(np.mean(pg_losses)), "vf_loss": float(np.mean(vf_losses)),
                "entropy": float(np.mean(ent_losses)),
            })

            if update % args.eval_every == 0:
                eval_score = run_full_eval(eval_env, actor, agent_ids, agents, device)
                print(f"  >> Eval @ update {update}: mean-per-agent-reward sum (avg over 3 scenarios) = {eval_score:.3f} "
                      f"(best so far: {best_eval_score:.3f})")
                log_rows[-1]["eval_score"] = eval_score

                if eval_score > best_eval_score:
                    best_eval_score = eval_score
                    no_improve = 0
                    torch.save(actor.state_dict(), best_actor_path)
                    torch.save(critic.state_dict(), best_critic_path)
                    with open(best_score_path, "w") as f:
                        f.write(f"{best_eval_score:.6f}\n")
                    print(f"  >> New best model saved to {best_actor_path}")
                    # Keep per_agent/ mirroring best_actor.pt, since that is the
                    # checkpoint every evaluation script uses and therefore the
                    # one that should be deployed. Exporting from the FINAL
                    # weights instead would ship a different (worse) controller
                    # than the numbers reported for the run.
                    if isinstance(actor, IndependentActors):
                        actor.save_per_agent(os.path.join(models_dir, "per_agent"), agents)
                else:
                    no_improve += 1
                    print(f"  >> No improvement ({no_improve}/{args.patience})")
                    if no_improve >= args.patience:
                        print(f"\n>> Early stopping: no eval improvement for {args.patience} evals.")
                        break
    except KeyboardInterrupt:
        print("\n>> Training interrupted manually.")
    finally:
        torch.save(actor.state_dict(), final_actor_path)
        torch.save(critic.state_dict(), final_critic_path)
        print(f">> Final model saved to {final_actor_path}")

        # Per-intersection files for the FINAL weights go to their own folder.
        # per_agent/ is left mirroring best_actor.pt (written at each new best)
        # because that is the checkpoint the reported numbers refer to.
        if isinstance(actor, IndependentActors):
            deploy_dir = os.path.join(models_dir, "per_agent_final")
            paths = actor.save_per_agent(deploy_dir, agents)
            print(f">> Per-intersection actors: {len(paths)} final in {deploy_dir}, "
                  f"best-checkpoint copies in {os.path.join(models_dir, 'per_agent')}")

        if log_rows:
            with open(log_path, "w", newline="") as f:
                fieldnames = sorted(set(k for row in log_rows for k in row))
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(log_rows)
            print(f">> Training log written to {log_path}")

        executor.shutdown(wait=False)
        for env in envs:
            env.close()
        eval_env.close()


# Fixed SUMO seeds for training-time evaluation, one per scenario.
# Deliberately NOT the BASE_SEEDS used by compare_algorithms.py: selecting the
# best checkpoint on the same traffic the final comparison reports would be
# selecting on the test set. These stay a held-out validation set instead.
EVAL_SEEDS = (777001, 777002, 777003)


def run_eval_episode(eval_env, actor, agent_ids, agents, device, route_idx=None,
                     deterministic=True, seed=None):
    """One full episode, deterministic policy, scored on the raw local reward
    (independent of whatever --reward-mode this run was trained with) so
    runs across different reward modes stay comparable on one yardstick.

    `seed` pins SUMO's own simulation randomness. Without it, fixing route_idx
    is not enough for a repeatable episode - reset() draws a fresh SUMO seed
    from the env's RNG, and that alone moves the score enough to make the
    best-checkpoint choice and the early-stopping counter respond to luck
    rather than to the policy."""
    options = {"route_idx": route_idx} if route_idx is not None else None
    obs_dict, _ = eval_env.reset(seed=seed, options=options)
    total = 0.0
    n_agents = len(agents)
    while eval_env.agents:
        obs_arr = dict_to_array(obs_dict, agents)
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=device)
        with torch.no_grad():
            actions_t, _ = actor.act(obs_t, agent_ids, deterministic=deterministic)
        actions_np = actions_t.cpu().numpy()
        actions = {agents[j]: int(actions_np[j]) for j in range(n_agents)}
        obs_dict, rewards, terms, truncs, infos = eval_env.step(actions)
        total += float(np.mean(list(rewards.values())))
    return total


def run_full_eval(eval_env, actor, agent_ids, agents, device, deterministic=True):
    """Average one deterministic episode per scenario (morning/midday/evening).
    A single random-scenario eval is dominated by which scenario happened to
    get drawn - evening's calibrated demand is ~1.7x midday's, so that alone
    swings the raw episode return by thousands, unrelated to policy quality.
    Averaging over all 3 scenarios every time removes that confound so
    successive eval_score values are actually comparable, which both the
    best-model checkpoint and the early-stopping patience counter depend on.
    Each scenario also runs on a fixed SUMO seed (EVAL_SEEDS), so the only
    thing that varies between two evals is the policy itself."""
    scores = [
        run_eval_episode(eval_env, actor, agent_ids, agents, device, route_idx=i,
                         deterministic=deterministic, seed=EVAL_SEEDS[i % len(EVAL_SEEDS)])
        for i in range(len(eval_env.route_files))
    ]
    return float(np.mean(scores))


if __name__ == "__main__":
    main()
