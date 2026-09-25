"""
VDN / QMIX trainer (value-decomposition CTDE) for the SUMO traffic signal env.

Third of the three MARL families in this project's comparison:

    train_sb3.py    independent learners, parameter-shared  (IPPO/DQN/A2C/QRDQN)
    train_mappo.py  policy-gradient CTDE, centralized critic (MAPPO)
    train_vdn.py    value decomposition CTDE                 (VDN, QMIX)  <- here

What is actually different here, and why it is worth a run: the other two give
each intersection its own reward. This one gives the whole network a SINGLE
team reward and then learns how to split the credit, by requiring the joint
value to factor as a monotone function of the per-agent values. See
vdn_model.py for why that monotonicity is what keeps deployment decentralized.

That matters because "team reward" on its own was measured to be the worst
setting for MAPPO here (-1052.7 vs -777.9 local): the signal is too diffuse,
each junction is rewarded for whatever happened elsewhere. VDN/QMIX are the
textbook fix for exactly that. If they still lose, the finding is not "team
reward is bad" but the stronger "even structured credit assignment cannot
recover it on this network", which is a result worth reporting.

Usage:
    python train_vdn.py --mixer vdn  --timesteps 300000
    python train_vdn.py --mixer qmix --timesteps 300000
    python train_vdn.py --mixer vdn  --resume --timesteps 100000
"""
import argparse
import copy
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from sumo_env import env_creator
from mappo_model import agent_onehot_matrix
from vdn_model import AgentQNetworks, make_mixer
from train_mappo import EVAL_SEEDS, dict_to_array, make_envs, vec_reset, vec_step


class ReplayBuffer:
    """Stores JOINT transitions - all ten intersections' observations, actions
    and the one team reward from the same step, kept together.

    They cannot be stored per-agent and sampled independently: the mixer needs
    the whole team's Q values for one specific timestep to compute Q_tot, and
    the global state that goes with it.
    """

    def __init__(self, capacity, n_agents, obs_dim, state_dim):
        self.capacity = capacity
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, n_agents), dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs, state, actions, reward, next_obs, next_state, done):
        i = self.ptr
        self.obs[i] = obs
        self.state[i] = state
        self.actions[i] = actions
        self.reward[i] = reward
        self.next_obs[i] = next_obs
        self.next_state[i] = next_state
        self.done[i] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return (self.obs[idx], self.state[idx], self.actions[idx], self.reward[idx],
                self.next_obs[idx], self.next_state[idx], self.done[idx])


def epsilon_at(step, total, start, end, frac):
    """Linear decay from `start` to `end` over the first `frac` of training."""
    span = max(1.0, total * frac)
    return float(max(end, start + (end - start) * (step / span)))


def run_eval_episode(eval_env, qnet, agent_ids, agents, device, route_idx, seed):
    """One greedy episode, scored on the RAW LOCAL reward.

    Deliberately the same yardstick train_mappo.py uses, even though this run
    trains on the team reward - otherwise VDN's eval number would be measuring
    a different quantity from MAPPO's and the two could not be compared. (They
    happen to coincide anyway: the env's team reward is the mean local reward,
    and this score sums the per-step mean.) Also returns the fraction of
    "switch" actions, which is the cheap collapse detector: a policy stuck at
    0.0 or 1.0 has stopped reading its observations.
    """
    obs_dict, _ = eval_env.reset(seed=seed, options={"route_idx": route_idx})
    total, n_switch, n_act = 0.0, 0, 0
    while eval_env.agents:
        obs_t = torch.as_tensor(dict_to_array(obs_dict, agents), dtype=torch.float32, device=device)
        with torch.no_grad():
            greedy = qnet.greedy(obs_t, agent_ids).cpu().numpy()
        actions = {agents[j]: int(greedy[j]) for j in range(len(agents))}
        # "switch" is action 1 only in the cyclic action space; under phase
        # selection it is any action other than the phase already showing.
        # Summing raw action indices there would count a jump to phase 3 as
        # three switches and make the collapse detector meaningless.
        if eval_env.action_mode == "cyclic":
            n_switch += int(greedy.sum())
        else:
            n_switch += sum(
                int(greedy[j]) != eval_env.tls_phases[agents[j]]['current_green_idx']
                for j in range(len(agents)))
        n_act += len(agents)
        obs_dict, rewards, terms, truncs, infos = eval_env.step(actions)
        total += float(np.mean(list(rewards.values())))
    return total, n_switch / max(1, n_act)


def run_full_eval(eval_env, qnet, agent_ids, agents, device):
    """Mean over the three scenarios, each on its own held-out SUMO seed."""
    out = [run_eval_episode(eval_env, qnet, agent_ids, agents, device, i,
                            EVAL_SEEDS[i % len(EVAL_SEEDS)])
           for i in range(len(eval_env.route_files))]
    return float(np.mean([s for s, _ in out])), float(np.mean([b for _, b in out]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixer", type=str, default="vdn", choices=["vdn", "qmix"],
                        help="vdn: Q_tot = sum of per-agent Q (no parameters). "
                             "qmix: state-conditioned monotone mixing network.")
    parser.add_argument("--timesteps", type=int, default=300000,
                        help="Total decision-steps across all envs - counted the same "
                             "way train_mappo.py counts global_step, so the two families "
                             "can be given an equal interaction budget.")
    parser.add_argument("--num-envs", type=int, default=2, help="Parallel SUMO instances")
    parser.add_argument("--buffer-size", type=int, default=100000, help="Joint transitions")
    parser.add_argument("--batch-size", type=int, default=64, help="Joint transitions per gradient step")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--train-freq", type=int, default=2, help="Gradient step every N vec-steps")
    parser.add_argument("--target-update", type=int, default=200, help="Hard target sync every N gradient steps")
    parser.add_argument("--learning-starts", type=int, default=2000, help="Transitions collected before training")
    parser.add_argument("--action-mode", type=str, default="cyclic",
                        choices=["cyclic", "phase"],
                        help="cyclic: Discrete(2), extend or advance to the next green. "
                             "phase: Discrete(max green phases), the action IS the phase "
                             "to show, so an empty approach can be skipped. Unlike "
                             "--reward-profile this changes the network's output size, so "
                             "a checkpoint only loads in the mode it was trained in.")
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--exploration-frac", type=float, default=0.3)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--eval-every", type=int, default=2560,
                        help="Env-steps between evals (2560 = train_mappo.py's 10 updates x 256)")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--route-file", type=str,
                        default="routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
                        help="Comma-separated scenario route files, e.g. a demand-scaled set "
                             "from generate_routes.py --demand-scale. Training and the "
                             "checkpoint-selecting eval both use them.")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    net_file = "map.net.xml"
    route_file = args.route_file
    sim_max_time = 3600

    run_name = args.run_name or args.mixer.upper()
    models_dir = os.path.join("models_vdn", run_name)
    log_dir = os.path.join("logs_vdn", run_name)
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

    print(f"\n>> Training {run_name} (value decomposition, CTDE)")
    print(f">> Team reward, monotone mixer, decentralized greedy execution")
    print(f">> Parallel SUMO instances: {args.num_envs}, budget {args.timesteps} decision-steps\n")

    # reward_mode="team": every agent receives the SAME reward. That is the
    # whole premise of value decomposition - there is one number for the
    # network and the mixer has to work out who earned it.
    envs = make_envs(args.num_envs, net_file, route_file, sim_max_time,
                     reward_mode="team", reward_alpha=0.5,
                     base_seed=args.seed, use_gui=args.gui,
                     action_mode=args.action_mode)
    eval_env = env_creator({
        "net_file": net_file, "route_file": route_file, "sim_max_time": sim_max_time,
        # must match training: the Q-network's output layer is sized to it
        "action_mode": args.action_mode,
        "reward_mode": "local",   # scored on the same yardstick as every other family
        "seed": args.seed + 9999,
    })

    agents = envs[0].possible_agents
    n_agents = len(agents)
    obs_dim = envs[0].max_obs_dim
    state_dim = envs[0].state_space.shape[0]
    device = torch.device(args.device)

    n_actions = envs[0].action_spaces[agents[0]].n
    qnet = AgentQNetworks(obs_dim, n_agents, n_actions=n_actions).to(device)
    qnet.set_action_mask(envs[0].action_mask_matrix())
    # actions a junction does not have, per agent, for masked exploration below
    n_valid = np.array([envs[0].n_green_phases[a] if args.action_mode == "phase"
                        else 2 for a in agents])
    mixer = make_mixer(args.mixer, n_agents, state_dim).to(device)
    qnet_target = copy.deepcopy(qnet).eval()
    mixer_target = copy.deepcopy(mixer).eval()
    params = list(qnet.parameters()) + list(mixer.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr)

    print(f">> Q-networks: {sum(p.numel() for p in qnet.parameters()):,} params "
          f"({n_agents} separate brains), mixer: {sum(p.numel() for p in mixer.parameters()):,} params\n")

    best_q_path = os.path.join(models_dir, "best_actor.pt")     # named to match the MAPPO loaders
    best_mixer_path = os.path.join(models_dir, "best_mixer.pt")
    best_score_path = os.path.join(models_dir, "best_eval.txt")
    final_q_path = os.path.join(models_dir, "qnet_final.pt")
    final_mixer_path = os.path.join(models_dir, "mixer_final.pt")

    if args.resume and os.path.exists(final_q_path):
        print(f">> Resuming from {final_q_path}")
        qnet.load_state_dict(torch.load(final_q_path, map_location=device))
        if os.path.exists(final_mixer_path):
            mixer.load_state_dict(torch.load(final_mixer_path, map_location=device))
        qnet_target = copy.deepcopy(qnet).eval()
        mixer_target = copy.deepcopy(mixer).eval()

    agent_ids = agent_onehot_matrix(n_agents, device=device)              # (N, N)
    agent_ids_envs = agent_ids.repeat(args.num_envs, 1)                   # (num_envs*N, N)
    buffer = ReplayBuffer(args.buffer_size, n_agents, obs_dim, state_dim)

    executor = ThreadPoolExecutor(max_workers=args.num_envs)
    reset_results = vec_reset(envs, executor)
    obs_current = [dict_to_array(o, agents) for o, _ in reset_results]
    state_current = [e.state() for e in envs]

    global_step = 0
    grad_steps = 0
    vec_steps = 0
    next_eval = args.eval_every
    best_eval = -float("inf")
    # Carry the previous run's best score across a --resume. Without this,
    # best_eval restarts at -inf, so the FIRST eval of the resumed run
    # overwrites best_actor.pt no matter how much worse it is - silently
    # downgrading the checkpoint that every evaluation script reads. The
    # resumed weights come from qnet_final.pt, which is by definition not the
    # best one, so that first eval is usually worse.
    if args.resume and os.path.exists(best_score_path):
        with open(best_score_path) as f:
            best_eval = float(f.read().strip())
        print(f">> Carrying forward previous best eval: {best_eval:.1f}")
    no_improve = 0
    losses = []
    running_ep_return = np.zeros(args.num_envs, dtype=np.float32)
    episode_returns = []
    log_rows = []

    try:
        while global_step < args.timesteps:
            eps = epsilon_at(global_step, args.timesteps, args.eps_start,
                             args.eps_end, args.exploration_frac)

            obs_t = torch.as_tensor(np.concatenate(obs_current, axis=0),
                                    dtype=torch.float32, device=device)
            with torch.no_grad():
                greedy = qnet.greedy(obs_t, agent_ids_envs).cpu().numpy().reshape(args.num_envs, n_agents)
            # Per-agent independent epsilon-greedy, the standard VDN/QMIX
            # exploration scheme: exploring the joint action space uniformly
            # would need 2^10 samples to cover it once.
            explore = rng.random((args.num_envs, n_agents)) < eps
            # Exploration must respect the mask too: a uniform draw over the
            # full action space would hand a 3-phase junction an action it does
            # not have, which the env would silently fold back onto a real phase
            # and so bias exploration towards that one.
            random_a = rng.integers(0, np.broadcast_to(n_valid, greedy.shape))
            actions_np = np.where(explore, random_a, greedy)

            actions_per_env = [{agents[j]: int(actions_np[i, j]) for j in range(n_agents)}
                               for i in range(args.num_envs)]
            step_results = vec_step(envs, actions_per_env, executor)

            next_obs_current = [None] * args.num_envs
            next_state_current = [None] * args.num_envs
            for i, (obs_i, rewards_i, terms_i, truncs_i, infos_i) in enumerate(step_results):
                done_i = bool(all(terms_i.values()) if terms_i else True)
                # every agent gets the identical team reward under reward_mode="team"
                team_r = float(np.mean([rewards_i[a] for a in agents]))
                # The TERMINAL observation/state must be what goes into the
                # buffer, not the post-reset one - bootstrapping off the next
                # episode's first state would leak across the boundary. The
                # done flag zeroes it in the target anyway, but next_state also
                # feeds QMIX's mixer, so it has to be the honest one.
                term_obs = dict_to_array(obs_i, agents)
                term_state = envs[i].state()
                buffer.add(obs_current[i], state_current[i], actions_np[i], team_r,
                           term_obs, term_state, float(done_i))

                running_ep_return[i] += team_r
                if done_i:
                    episode_returns.append(float(running_ep_return[i]))
                    running_ep_return[i] = 0.0
                    reset_obs, _ = envs[i].reset()
                    next_obs_current[i] = dict_to_array(reset_obs, agents)
                    next_state_current[i] = envs[i].state()
                else:
                    next_obs_current[i] = term_obs
                    next_state_current[i] = term_state

            obs_current = next_obs_current
            state_current = next_state_current
            global_step += args.num_envs
            vec_steps += 1

            # ---- learn ----
            if buffer.size >= args.learning_starts and vec_steps % args.train_freq == 0:
                b_obs, b_state, b_act, b_rew, b_next_obs, b_next_state, b_done = \
                    buffer.sample(args.batch_size, rng)
                B = b_obs.shape[0]
                onehot = agent_ids.repeat(B, 1)                              # (B*N, N)

                t_obs = torch.as_tensor(b_obs.reshape(B * n_agents, obs_dim), device=device)
                t_next_obs = torch.as_tensor(b_next_obs.reshape(B * n_agents, obs_dim), device=device)
                t_state = torch.as_tensor(b_state, device=device)
                t_next_state = torch.as_tensor(b_next_state, device=device)
                t_act = torch.as_tensor(b_act, device=device)
                t_rew = torch.as_tensor(b_rew, device=device)
                t_done = torch.as_tensor(b_done, device=device)

                q_all = qnet(t_obs, onehot).view(B, n_agents, -1)
                chosen = q_all.gather(2, t_act.unsqueeze(-1)).squeeze(-1)     # (B, N)
                q_tot = mixer(chosen, t_state)

                with torch.no_grad():
                    # Double Q: the ONLINE net picks the next action, the TARGET
                    # net values it. Without this the max operator inside a
                    # ten-agent sum compounds ten overestimates into Q_tot.
                    next_greedy = qnet(t_next_obs, onehot).view(B, n_agents, -1).argmax(dim=2)
                    q_next = qnet_target(t_next_obs, onehot).view(B, n_agents, -1)
                    chosen_next = q_next.gather(2, next_greedy.unsqueeze(-1)).squeeze(-1)
                    q_tot_next = mixer_target(chosen_next, t_next_state)
                    target = t_rew + args.gamma * (1.0 - t_done) * q_tot_next

                # Huber, not MSE: the reward carries a teleport penalty that
                # spikes by an order of magnitude, and squaring that turns one
                # bad transition into a gradient that dominates the batch.
                loss = nn.functional.smooth_l1_loss(q_tot, target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                optimizer.step()

                losses.append(loss.item())
                grad_steps += 1
                if grad_steps % args.target_update == 0:
                    qnet_target.load_state_dict(qnet.state_dict())
                    mixer_target.load_state_dict(mixer.state_dict())

            # ---- evaluate ----
            if global_step >= next_eval:
                next_eval += args.eval_every
                mean_ret = float(np.mean(episode_returns)) if episode_returns else float("nan")
                mean_loss = float(np.mean(losses)) if losses else float("nan")
                eval_score, switch_frac = run_full_eval(eval_env, qnet, agent_ids, agents, device)

                flag = ""
                if switch_frac <= 0.01 or switch_frac >= 0.99:
                    flag = "  <-- COLLAPSED (constant action)"
                print(f"step {global_step}/{args.timesteps} | eps {eps:.3f} | "
                      f"grad {grad_steps} | loss {mean_loss:.4f} | "
                      f"train ep return {mean_ret:.1f} | eval {eval_score:.1f} "
                      f"(best {best_eval:.1f}) | switch {switch_frac:.1%}{flag}")

                log_rows.append({
                    "global_step": global_step, "epsilon": eps, "grad_steps": grad_steps,
                    "loss": mean_loss, "mean_ep_return": mean_ret,
                    "episodes": len(episode_returns), "eval_score": eval_score,
                    "switch_frac": switch_frac,
                })
                losses, episode_returns = [], []

                if eval_score > best_eval:
                    best_eval = eval_score
                    no_improve = 0
                    torch.save(qnet.state_dict(), best_q_path)
                    torch.save(mixer.state_dict(), best_mixer_path)
                    with open(best_score_path, "w") as f:
                        f.write(f"{best_eval:.6f}\n")
                    # per_agent/ mirrors the BEST checkpoint, because that is
                    # the one every evaluation script reads and therefore the
                    # one that would actually be deployed.
                    qnet.save_per_agent(os.path.join(models_dir, "per_agent"), agents)
                    print(f"  >> new best, saved to {best_q_path} (+ per_agent/)")
                else:
                    no_improve += 1
                    if no_improve >= args.patience:
                        print(f"\n>> Early stopping: {args.patience} evals without improvement.")
                        break
    except KeyboardInterrupt:
        print("\n>> Interrupted.")
    finally:
        torch.save(qnet.state_dict(), final_q_path)
        torch.save(mixer.state_dict(), final_mixer_path)
        qnet.save_per_agent(os.path.join(models_dir, "per_agent_final"), agents)
        print(f">> Final weights: {final_q_path}")
        if log_rows:
            with open(log_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for r in log_rows for k in r}))
                w.writeheader()
                w.writerows(log_rows)
            print(f">> Log: {log_path}")
        print(f">> Best eval score: {best_eval:.1f}")
        executor.shutdown(wait=False)
        for e in envs:
            e.close()
        eval_env.close()


if __name__ == "__main__":
    main()
